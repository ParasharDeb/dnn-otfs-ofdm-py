import math

import numpy as np


def simulate_channel(cfg, ch, s: np.ndarray, noiseVar: float, rng: np.random.Generator) -> np.ndarray:
    """Pass a time-domain signal through the doubly-dispersive channel + AWGN.

        r(t) = sum_p g_p * exp(j*2*pi*nu_p*t) * s(t - tau_p) + w(t)

    * Fractional delays: band-limited interpolation as a linear phase in the
      frequency domain of the zero-padded frame (axis [0, Fs), same convention
      as compute_tf_channel).
    * Doppler: per-sample phase rotation with absolute time t = n*Ts.
    * AWGN: complex Gaussian, variance noiseVar per sample (= per RE).
    """
    Ts = 1 / (cfg.sys.Nfft * cfg.sys.scs)
    L = s.size
    pad = math.ceil(np.max(ch.tau) / Ts) + 8
    Lp = L + pad

    S = np.fft.fft(np.concatenate([s.ravel(), np.zeros(pad)]))
    f = np.arange(Lp) / Lp / Ts
    t = np.arange(Lp) * Ts

    r = np.zeros(Lp, dtype=complex)
    for p in range(ch.gain.size):
        sp = np.fft.ifft(S * np.exp(-1j * 2 * np.pi * f * ch.tau[p]))
        r += ch.gain[p] * np.exp(1j * 2 * np.pi * ch.nu[p] * t) * sp
    r = r[:L]
    return r + np.sqrt(noiseVar / 2) * (rng.standard_normal(L) + 1j * rng.standard_normal(L))
