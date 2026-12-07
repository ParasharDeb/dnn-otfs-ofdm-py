import math
from functools import lru_cache

import numpy as np

_erfc = np.vectorize(math.erfc, otypes=[float])


def qam_ber(sinr, qamOrder: int) -> np.ndarray:
    """Uncoded Gray-mapped square M-QAM bit error rate at a given (linear) SINR.

    Residual interference after equalisation (ICI, inter-waveform leakage,
    LMMSE residual) is treated as Gaussian, so the AWGN BER curve is evaluated
    at the post-equaliser SINR (validated by validate_link_abstraction).

    A lookup table of log10(BER) on a fine SINR grid in dB is built once per
    QAM order and interpolated, which is much faster than the exact formula per RE.
    """
    assert qamOrder in (4, 16, 64, 256)
    sinr = np.asarray(sinr, dtype=float)
    tblSinrDb, tblLogBer = _table(qamOrder)
    sinrDb = 10 * np.log10(np.maximum(sinr, 1e-12))
    sinrDb = np.clip(sinrDb, tblSinrDb[0], tblSinrDb[-1])
    return 10 ** np.interp(sinrDb, tblSinrDb, tblLogBer)


@lru_cache(maxsize=None)
def _table(qamOrder: int):
    sinrDb = np.round(np.arange(-30, 60 + 1e-9, 0.05), 10)
    logBer = np.log10(np.maximum(ber_exact(sinrDb, qamOrder), 1e-300))
    sinrDb.setflags(write=False)
    logBer.setflags(write=False)
    return sinrDb, logBer


def ber_exact(sinrDb, Mq: int) -> np.ndarray:
    """Exact BER of Gray-coded square M-QAM (Cho & Yoon, IEEE Trans. Commun., 2002)."""
    g = 10 ** (np.asarray(sinrDb, dtype=float) / 10)
    L = int(round(math.sqrt(Mq)))
    qf = lambda x: 0.5 * _erfc(x / math.sqrt(2))       # noqa: E731
    ber = np.zeros_like(g)
    for kk in range(1, int(math.log2(L)) + 1):
        Pk = np.zeros_like(g)
        for i in range(int((1 - 2 ** (-kk)) * L)):
            w = (-1) ** math.floor(i * 2 ** (kk - 1) / L) * (2 ** (kk - 1) - math.floor(i * 2 ** (kk - 1) / L + 0.5))
            Pk = Pk + w * 2 * qf((2 * i + 1) * np.sqrt(3 * g / (Mq - 1)))
        ber = ber + Pk / L
    ber = ber / math.log2(L)
    return np.clip(ber, 0, 0.5)
