import numpy as np

from ..config import Struct
from ..optimization.compute_score import compute_score


def preprocess_dataset(ds, cfg) -> Struct:
    """Labels (for the current weights), train/val/test split, normalisation.

    1. Re-labelling from the stored per-candidate metrics with the CURRENT cfg.obj.
    2. Split 70/15/15 (cfg.data.split), stratified by label.  Every sample is an
       independent channel realisation, so no channel is shared between subsets.
    3. Z-score normalisation with TRAINING-set statistics only.

    Output fields:
      XTrain/XVal/XTest, YTrain/YVal/YTest (int class index 0..A-1 or N_OFDM/N_total),
      idxTrain/idxVal/idxTest, labelIdx [nS] (0-based), score [nS x A],
      norm.mu, norm.sigma, classNames, candidates, featureNames, mode
    """
    nS = ds.X.shape[0]
    assert nS == ds.meta.snr_dB.size, "preprocess_dataset: inconsistent dataset."
    A = ds.candidates.size

    # ---------------------------------------------------------------- 1. labels
    score, _ = compute_score(ds.metrics.SE, ds.metrics.BER, ds.metrics.Pd, ds.meta.snr_dB, cfg.obj,
                             (ds.N_total - ds.candidates) / ds.N_total)
    labelIdx = np.argmax(score, axis=1)
    changed = int(np.sum(labelIdx != ds.labelIdx))
    if changed:
        print(f"  Objective weights differ from generation time: {changed} of {nS} labels changed.")

    # ---------------------------------------------------------------- 2. stratified split
    rng = np.random.default_rng(cfg.seed)
    sp = cfg.data.split
    tr, va, te = [], [], []
    for c in range(A):
        ic = np.flatnonzero(labelIdx == c)
        ic = ic[rng.permutation(ic.size)]
        nTr = int(round(sp[0] * ic.size))
        nVa = int(round(sp[1] * ic.size))
        tr.append(ic[:nTr])
        va.append(ic[nTr:nTr + nVa])
        te.append(ic[nTr + nVa:])
    idxTr = np.concatenate(tr)
    idxTr = idxTr[rng.permutation(idxTr.size)]
    idxVa = np.sort(np.concatenate(va))
    idxTe = np.sort(np.concatenate(te))
    assert not (set(idxTr) & set(idxVa) or set(idxTr) & set(idxTe) or set(idxVa) & set(idxTe)), \
        "Split overlap detected."
    assert idxTr.size + idxVa.size + idxTe.size == nS, "Split lost samples."

    # ---------------------------------------------------------------- 3. normalisation
    mu = ds.X[idxTr].mean(axis=0)
    sigma = ds.X[idxTr].std(axis=0, ddof=1)
    sigma[sigma < 1e-12] = 1.0                    # constant feature -> leave centred only

    def nrm(X):
        return (X - mu) / sigma

    data = Struct(
        mode=cfg.dnn.mode, candidates=ds.candidates, classNames=[str(c) for c in ds.candidates],
        featureNames=list(ds.featureNames), labelIdx=labelIdx, score=score,
        idxTrain=idxTr, idxVal=idxVa, idxTest=idxTe,
        XTrain=nrm(ds.X[idxTr]), XVal=nrm(ds.X[idxVa]), XTest=nrm(ds.X[idxTe]),
        norm=Struct(mu=mu, sigma=sigma),
    )
    if cfg.dnn.mode == "classification":
        data.YTrain, data.YVal, data.YTest = labelIdx[idxTr], labelIdx[idxVa], labelIdx[idxTe]
    else:   # regression target scaled to [0, 1]: N_OFDM / N_total
        reg = ds.candidates[labelIdx] / ds.N_total
        data.YTrain, data.YVal, data.YTest = reg[idxTr], reg[idxVa], reg[idxTe]

    print(f"  Split: {idxTr.size} train / {idxVa.size} val / {idxTe.size} test, "
          f"{ds.X.shape[1]} features, {A} classes.")
    return data
