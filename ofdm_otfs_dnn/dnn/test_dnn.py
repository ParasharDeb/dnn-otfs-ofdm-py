import numpy as np

from ..config import Struct
from .predict_allocation import predict_allocation

RESULT_METRICS = ("SE", "BER", "BER_OFDM", "BER_OTFS", "SINR_OFDM_dB", "SINR_OTFS_dB", "Pd", "sensSINR_dB")
RULE_NAMES = ["optimal", "dnn", "allOTFS", "allOFDM", "half", "bestFixed"]


def test_dnn(cfg, model, ds, data) -> Struct:
    """Apply the trained DNN to the held-out test set and score its decisions exactly.

    The dataset holds the true metrics of ALL candidate splits, so the
    performance of the DNN's chosen split is a table lookup.

    Compared decision rules:
      optimal   : exhaustive-search label (genie)
      dnn       : DNN prediction from the imperfect observations
      allOTFS   : fixed N_OFDM = 0
      allOFDM   : fixed N_OFDM = N_total
      half      : fixed N_OFDM = N_total/2
      bestFixed : the fixed split with the highest mean TRAINING score

    Output: results.<rule>.{idx, nOFDM, SE, BER, ..., Pd, score}, snr_dB, meta,
            dnnScores, dnnBatchTime_s, ruleNames
    """
    idxT = data.idxTest
    nT = idxT.size
    A = ds.candidates.size
    cand = ds.candidates

    nPred, _, scores, tBatch = predict_allocation(model, ds.X[idxT])
    predIdx = np.searchsorted(cand, nPred)
    assert np.all(cand[predIdx] == nPred), "test_dnn: prediction outside the candidate set."

    bestFixedIdx = int(np.argmax(data.score[data.idxTrain].mean(axis=0)))
    rules = dict(
        optimal=data.labelIdx[idxT],
        dnn=predIdx,
        allOTFS=np.zeros(nT, dtype=int),
        allOFDM=np.full(nT, A - 1),
        half=np.full(nT, int(np.flatnonzero(cand == cfg.sys.N_total // 2)[0])),
        bestFixed=np.full(nT, bestFixedIdx),
    )

    results = Struct()
    for r, k in rules.items():
        R = Struct(idx=k, nOFDM=cand[k])
        for m in RESULT_METRICS:
            setattr(R, m, getattr(ds.metrics, m)[idxT, k])
        R.score = data.score[idxT, k]
        setattr(results, r, R)

    results.ruleNames = RULE_NAMES
    results.bestFixedNofdm = int(cand[bestFixedIdx])
    results.snr_dB = ds.meta.snr_dB[idxT]
    results.meta = Struct(**{f: v[idxT] for f, v in vars(ds.meta).items()})
    results.dnnScores = scores
    results.dnnBatchTime_s = tBatch
    results.numTest = nT
    results.candidates = cand
    results.N_total = cfg.sys.N_total
    print(f"Tested DNN on {nT} held-out samples (batch inference {1e3 * tBatch:.2f} ms total).")
    return results
