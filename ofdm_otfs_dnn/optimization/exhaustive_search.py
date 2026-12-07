import time

import numpy as np

from ..config import Struct
from ..simulation.compute_tf_channel import compute_tf_channel
from ..simulation.evaluate_allocation import evaluate_allocation
from .compute_score import compute_score

METRIC_FIELDS = ("SE", "BER", "BER_OFDM", "BER_OTFS", "SINR_OFDM_dB", "SINR_OTFS_dB", "Pd", "sensSINR_dB")


def exhaustive_search(cfg, ch, scene, snr_dB, H=None) -> Struct:
    """Conventional baseline: evaluate every candidate split, keep the best.

    This is the "genie" optimiser that produces the ground-truth labels.  It
    needs the full delay-Doppler channel and the sensing scene, which a real
    system would not have.  Cost: numel(candidates) full link evaluations
    (dominated by the OTFS LMMSE, O(N*M^3) per candidate).

    Output (arrays, one entry per candidate in cfg.alloc.candidates):
      candidates, SE, BER, BER_OFDM, BER_OTFS, SINR_OFDM_dB, SINR_OTFS_dB, Pd,
      sensSINR_dB, score, bestIdx (0-based), bestNofdm, bestNotfs, elapsed_s
    """
    cand = cfg.alloc.candidates
    A = cand.size
    t0 = time.perf_counter()

    if H is None:
        H = compute_tf_channel(cfg, ch)
    noiseVar = 10 ** (-snr_dB / 10)

    res = Struct(**{f: np.zeros(A) for f in METRIC_FIELDS})
    for a in range(A):
        m = evaluate_allocation(cfg, H, noiseVar, ch, scene, cand[a])
        for f in METRIC_FIELDS:
            getattr(res, f)[a] = getattr(m, f)

    res.score, _ = compute_score(res.SE, res.BER, res.Pd, snr_dB, cfg.obj,
                                 (cfg.sys.N_total - cand) / cfg.sys.N_total)
    res.bestIdx = int(np.argmax(res.score))      # ties -> smallest nOFDM (first index)
    res.candidates = cand
    res.bestNofdm = int(cand[res.bestIdx])
    res.bestNotfs = cfg.sys.N_total - res.bestNofdm
    res.elapsed_s = time.perf_counter() - t0
    assert res.bestNofdm + res.bestNotfs == cfg.sys.N_total, "Allocation constraint violated."
    return res
