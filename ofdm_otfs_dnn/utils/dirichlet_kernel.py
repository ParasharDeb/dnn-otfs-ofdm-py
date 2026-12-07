import numpy as np


def dirichlet_kernel(x, L: int) -> np.ndarray:
    """Normalised periodic sinc  D(x) = (1/L) * sum_{t=0}^{L-1} exp(j*2*pi*x*t/L).

    This kernel appears everywhere in multicarrier / delay-Doppler analysis:
      * An L-point DFT of a complex exponential whose frequency is x bins away
        from a DFT bin produces D(x) in that bin.  With x = j-k+nu/scs it gives
        the inter-carrier interference (ICI) caused by Doppler nu.
      * With x = (tau1-tau2)*M*scs it is the delay-domain response of an
        M-subcarrier band; with x = (nu1-nu2)*N*Tsym it is the Doppler-domain
        response of N symbols.

    D(0) = 1 and |D(x)| <= 1.  Output has the same shape as x.
    """
    x = np.asarray(x, dtype=float)
    assert int(L) == L and L > 0, "dirichlet_kernel: L must be a positive integer."
    den = L * np.sin(np.pi * x / L)
    with np.errstate(divide="ignore", invalid="ignore"):
        D = np.exp(1j * np.pi * x * (L - 1) / L) * np.sin(np.pi * x) / den
    # At x = m*L (m integer) the ratio is 0/0; its limit is exactly 1.
    singular = np.abs(den) < 1e-12
    D = np.where(singular, 1.0 + 0j, D)
    return D
