import numpy as np

from ..utils.dirichlet_kernel import dirichlet_kernel


def compute_tf_channel(cfg, ch) -> np.ndarray:
    """Exact time-frequency (TF) channel of a CP-multicarrier frame, including ICI.

    H = compute_tf_channel(cfg, ch)      H : [N x K x K] complex

    NOTE on layout: the MATLAB version returns K x K x N; here the symbol index
    comes FIRST so that H[n] is the K x K matrix of OFDM symbol n (contiguous,
    and directly usable by numpy's batched linear algebra).

    Both waveforms share one CP-OFDM modulator (K subcarriers, N symbols):
      * OFDM : QAM symbols are placed directly on the TF grid.
      * OTFS : QAM symbols live on a delay-Doppler grid, mapped to TF via ISFFT.
    After CP removal and FFT, symbol n is received as Y_n = H[n] @ X_n + W_n with
        H[n, k, j] = sum_p g_p exp(j2 pi nu_p t_n) exp(-j2 pi j scs tau_p) D_K(j - k + nu_p/scs)
        t_n = n*Tsym + Tcp
    Diagonal entries: per-subcarrier channel; off-diagonal: Doppler ICI (which
    also couples the OFDM and OTFS sub-bands).  Valid while every tau_p < Tcp.
    """
    K = cfg.sys.N_total
    N = cfg.sys.Nsym
    scs = cfg.sys.scs

    kIdx = np.arange(K)
    off = kIdx[None, :] - kIdx[:, None]                      # off[k, j] = j - k

    # G[p]: K x K TF response of path p without its Doppler phase rotation.
    Dp = dirichlet_kernel(off[None, :, :] + (ch.nu / scs)[:, None, None], K)         # P x K x K
    G = Dp * np.exp(-1j * 2 * np.pi * scs * ch.tau[:, None] * kIdx[None, :])[:, None, :]

    # Phase of every path at the start of each OFDM symbol (Doppler rotation).
    tn = np.arange(N) * cfg.sys.Tsym + cfg.sys.Tcp                                  # N
    C = ch.gain[:, None] * np.exp(1j * 2 * np.pi * ch.nu[:, None] * tn[None, :])     # P x N

    return np.einsum("pkj,pn->nkj", G, C, optimize=True)
