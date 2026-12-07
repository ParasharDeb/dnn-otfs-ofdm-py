import numpy as np

from ..config import Struct


def compute_score(SE, BER, Pd, snr_dB, obj, otfsFraction):
    """Weighted ISAC objective for one or more candidate allocations.

    SE, BER, Pd  : arrays of equal shape, one column per candidate
                   ([numSamples x numCandidates] or [numCandidates])
    snr_dB       : scalar or one value per sample (row)
    obj          : cfg.obj (alpha, beta, gamma, delta, berFloor)
    otfsFraction : [numCandidates] N_OTFS / N_total of each candidate

        score = alpha*SE_norm + beta*Pd - gamma*BER_norm - delta*C_norm

    SE_norm  = SE / log2(1 + SNR)
    BER_norm = (log10 BER - log10 berFloor) / (log10 0.5 - log10 berFloor), clipped to [0, 1]
    C_norm   = (N_OTFS/N_total)^3  (relative OTFS-LMMSE cost; delta = 0 by default)

    Returns (score, parts).
    """
    SE, BER, Pd = (np.asarray(a, dtype=float) for a in (SE, BER, Pd))
    assert SE.shape == BER.shape == Pd.shape, "compute_score: SE, BER, Pd shapes differ."
    otfsFraction = np.asarray(otfsFraction, dtype=float).ravel()
    assert otfsFraction.size == SE.shape[-1], "compute_score: otfsFraction must have one entry per candidate."

    snr = np.asarray(snr_dB, dtype=float)
    seRef = np.log2(1 + 10 ** (snr / 10))
    if SE.ndim == 2:
        seRef = seRef.reshape(-1, 1)
    seNorm = SE / seRef
    logBer = np.log10(np.maximum(BER, obj.berFloor))
    berNorm = (logBer - np.log10(obj.berFloor)) / (np.log10(0.5) - np.log10(obj.berFloor))
    berNorm = np.clip(berNorm, 0, 1)
    cNorm = otfsFraction ** 3

    score = obj.alpha * seNorm + obj.beta * Pd - obj.gamma * berNorm - obj.delta * cNorm
    parts = Struct(seNorm=seNorm, berNorm=berNorm, Pd=Pd, cNorm=cNorm)
    return score, parts
