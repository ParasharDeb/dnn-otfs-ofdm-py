import copy
import time

import numpy as np
import torch
from torch import nn

from ..config import Struct
from .build_dnn import build_dnn


def train_dnn(cfg, data) -> Struct:
    """Train the allocation DNN with Adam, LR schedule and early stopping.

    * Optimiser: Adam, mini-batches of cfg.dnn.miniBatchSize, shuffled every epoch
      (incomplete last mini-batch discarded, as in MATLAB)
    * Learning rate: x dropFactor every dropPeriod epochs
    * L2 regularisation on the weights (not biases) + dropout
    * Early stopping: stop when the validation loss has not improved for
      cfg.dnn.validationPatience checks; the best-validation network is returned
    * Reproducible: fixed seed, CPU

    Output 'model': net, mode, norm, candidates, N_total, step, featureNames,
    hiddenUnits, dropout, history.{iteration, trainLoss, valIteration, valLoss,
    valMetric, metricName}, trainingTime_s
    """
    d = cfg.dnn
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    F = data.XTrain.shape[1]
    A = data.candidates.size
    isCls = d.mode == "classification"
    net = build_dnn(d.hiddenUnits, d.dropout, d.mode, F, A)

    Xtr = torch.as_tensor(data.XTrain, dtype=torch.float32)
    Xva = torch.as_tensor(data.XVal, dtype=torch.float32)
    if isCls:
        Ytr = torch.as_tensor(data.YTrain, dtype=torch.long)
        Yva = torch.as_tensor(data.YVal, dtype=torch.long)
        lossFcn = nn.CrossEntropyLoss()
    else:
        Ytr = torch.as_tensor(data.YTrain, dtype=torch.float32).view(-1, 1)
        Yva = torch.as_tensor(data.YVal, dtype=torch.float32).view(-1, 1)
        lossFcn = nn.MSELoss()

    weights = [p for n, p in net.named_parameters() if n.endswith("weight")]
    biases = [p for n, p in net.named_parameters() if n.endswith("bias")]
    opt = torch.optim.Adam([{"params": weights, "weight_decay": d.l2Regularization},
                            {"params": biases, "weight_decay": 0.0}], lr=d.initialLearnRate)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=d.learnRateDropPeriod, gamma=d.learnRateDropFactor)

    nTr = Xtr.shape[0]
    bs = min(d.miniBatchSize, nTr)
    itPerEpoch = max(1, nTr // bs)

    hist = Struct(iteration=[], trainLoss=[], valIteration=[], valLoss=[], valMetric=[])
    hist.metricName = "Validation accuracy (%)" if isCls else "Validation RMSE of N_OFDM (subcarriers)"
    best = (np.inf, None)
    sinceBest = 0
    it = 0

    print(f"Training {d.mode} DNN (PyTorch {torch.__version__}), {F} features -> {A} classes, "
          f"{nTr} training samples...")
    print(f"  {'Epoch':>5} {'Iter':>7} {'TrainLoss':>10} {'ValLoss':>10} {'ValMetric':>10} {'LR':>9}")
    t0 = time.perf_counter()
    for epoch in range(1, d.maxEpochs + 1):
        net.train()
        perm = torch.as_tensor(rng.permutation(nTr))
        for b in range(itPerEpoch):
            idx = perm[b * bs:(b + 1) * bs]
            opt.zero_grad()
            loss = lossFcn(net(Xtr[idx]), Ytr[idx])
            loss.backward()
            opt.step()
            it += 1
            hist.iteration.append(it)
            hist.trainLoss.append(loss.item())

        if epoch % d.validationFrequencyEpochs == 0:
            net.eval()
            with torch.no_grad():
                out = net(Xva)
                vl = lossFcn(out, Yva).item()
                if isCls:
                    vm = 100.0 * (out.argmax(1) == Yva).float().mean().item()
                else:
                    vm = torch.sqrt(torch.mean((out - Yva) ** 2)).item() * cfg.sys.N_total
            hist.valIteration.append(it)
            hist.valLoss.append(vl)
            hist.valMetric.append(vm)
            if vl < best[0]:
                best = (vl, copy.deepcopy(net.state_dict()))
                sinceBest = 0
            else:
                sinceBest += 1
            if epoch == 1 or epoch % d.verboseEveryEpochs == 0:
                print(f"  {epoch:5d} {it:7d} {np.mean(hist.trainLoss[-itPerEpoch:]):10.4f} {vl:10.4f} "
                      f"{vm:10.3f} {sched.get_last_lr()[0]:9.2e}", flush=True)
            if sinceBest >= d.validationPatience:
                print(f"  Early stopping at epoch {epoch} (no validation improvement for "
                      f"{d.validationPatience} checks).")
                break
        sched.step()

    if best[1] is not None:
        net.load_state_dict(best[1])
    net.eval()

    model = Struct()
    model.trainingTime_s = time.perf_counter() - t0
    model.net = net
    model.mode = d.mode
    model.hiddenUnits = list(d.hiddenUnits)
    model.dropout = d.dropout
    model.norm = data.norm
    model.candidates = data.candidates
    model.N_total = cfg.sys.N_total
    model.step = cfg.alloc.step
    model.featureNames = data.featureNames
    model.history = Struct(**{k: (np.asarray(v) if isinstance(v, list) else v) for k, v in vars(hist).items()})
    print(f"Training finished in {model.trainingTime_s:.1f} s (best validation loss {best[0]:.4f}).")
    return model


def save_model(model: Struct, path: str, extra: dict | None = None) -> None:
    payload = dict(
        state_dict=model.net.state_dict(), mode=model.mode, hiddenUnits=model.hiddenUnits,
        dropout=model.dropout, mu=model.norm.mu, sigma=model.norm.sigma,
        candidates=model.candidates, N_total=model.N_total, step=model.step,
        featureNames=model.featureNames, history=vars(model.history),
        trainingTime_s=model.trainingTime_s,
    )
    payload.update(extra or {})
    torch.save(payload, path)


def load_model(path: str) -> Struct:
    p = torch.load(path, weights_only=False)
    A = len(p["candidates"])
    net = build_dnn(p["hiddenUnits"], p["dropout"], p["mode"], len(p["mu"]), A)
    net.load_state_dict(p["state_dict"])
    net.eval()
    return Struct(net=net, mode=p["mode"], hiddenUnits=p["hiddenUnits"], dropout=p["dropout"],
                  norm=Struct(mu=p["mu"], sigma=p["sigma"]), candidates=np.asarray(p["candidates"]),
                  N_total=p["N_total"], step=p["step"], featureNames=p["featureNames"],
                  history=Struct(**p["history"]), trainingTime_s=p["trainingTime_s"],
                  objUsed=p.get("objUsed"), datasetFingerprint=p.get("datasetFingerprint"))
