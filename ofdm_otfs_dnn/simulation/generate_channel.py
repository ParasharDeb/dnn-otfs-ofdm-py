import numpy as np

from ..config import Struct

# 3GPP TR 38.901 Table 7.7.2: normalised delays (units of the RMS delay spread)
# and average powers [dB].  These replace nrTDLChannel/info from MATLAB's 5G Toolbox.
_TDL = {
    "TDL-A": (
        [0.0000, 0.3819, 0.4025, 0.5868, 0.4610, 0.5375, 0.6708, 0.5750, 0.7618, 1.5375, 1.8978, 2.2242,
         2.1718, 2.4942, 2.5119, 3.0582, 4.0810, 4.4579, 4.5695, 4.7966, 5.0066, 5.3043, 9.6586],
        [-13.4, 0, -2.2, -4, -6, -8.2, -9.9, -10.5, -7.5, -15.9, -6.6, -16.7,
         -12.4, -15.2, -10.8, -11.3, -12.7, -16.2, -18.3, -18.9, -16.6, -19.9, -29.7],
    ),
    "TDL-C": (
        [0, 0.2099, 0.2219, 0.2329, 0.2176, 0.6366, 0.6448, 0.6560, 0.6584, 0.7935, 0.8213, 0.9336,
         1.2285, 1.3083, 2.1704, 2.7105, 4.2589, 4.6003, 5.4902, 5.6077, 6.3065, 6.6374, 7.0427, 8.6523],
        [-4.4, -1.2, -3.5, -5.2, -2.5, 0, -2.2, -3.9, -7.4, -7.1, -10.7, -11.1,
         -5.1, -6.8, -8.7, -13.2, -13.9, -13.9, -15.8, -17.1, -16, -15.7, -21.6, -22.8],
    ),
    # TDL-D: tap 1 = LOS (-0.2 dB) + Rayleigh (-13.5 dB) at the same delay, merged here
    # into one specular tap (K-factor ~13.3 dB), as the MATLAB model treats tap 1 as specular.
    "TDL-D": (
        [0, 0.035, 0.612, 1.363, 1.405, 1.804, 2.596, 1.775, 4.042, 7.937, 9.424, 9.708, 12.525],
        [10 * np.log10(10 ** (-0.2 / 10) + 10 ** (-13.5 / 10)),
         -18.8, -21, -22.8, -17.9, -20.1, -21.9, -22.9, -27.8, -23.6, -24.8, -30.0, -27.7],
    ),
}


def generate_channel(cfg, rng: np.random.Generator) -> Struct:
    """Draw one random doubly-dispersive (delay + Doppler) communication channel.

    Channel model (stated simplification, standard in the OTFS literature):
        h(tau, t) = sum_p  g_p * exp(j*2*pi*nu_p*t) * delta(tau - tau_p)
    i.e. P discrete paths, each with a complex gain g_p, a delay tau_p and ONE
    Doppler shift nu_p that is constant over the frame (~2.4 ms).  Fading
    comes from drawing new g_p for every realisation (block fading).

    * Power-delay profile: 3GPP TR 38.901 TDL-A / TDL-C (NLOS) and TDL-D (LOS),
      scaled to the drawn RMS delay spread.  If cfg.chan.useStandardProfiles is
      False an exponential PDP is used instead.
    * Static clutter: paths off fixed scatterers -> nu_p = 0.
    * Dynamic components: nu_p = fD * cos(theta_p) (Jakes/Clarke).  The fraction
      of dynamic paths is drawn per realisation (cfg.chan.dynamicFractionSet).
    * LOS profiles: the first tap is specular with a random deterministic phase
      (Rician fading); all other taps are Rayleigh.

    Output fields: profile, delaySpread [s], fDmax [Hz], dynFraction, isLOS,
    KfactorDB, tau [P], nu [P], gain [P complex], isDynamic [P], tauMax, nuMax.
    E{sum |gain|^2} = 1.
    """
    profiles = cfg.chan.profiles
    profile = profiles[rng.integers(len(profiles))]
    tauN, powLin, isLOS = _get_delay_profile(profile, cfg.chan.useStandardProfiles)

    # --- delay spread (log-uniform between the configured limits) --------------
    lo, hi = cfg.chan.delaySpreadRange
    ds = np.exp(np.log(lo) + rng.random() * (np.log(hi) - np.log(lo)))
    # All echoes must arrive inside the cyclic prefix (no ISI in this model).
    ds = min(ds, 0.95 * cfg.sys.Tcp / tauN.max())
    tau = tauN * ds
    P = tau.size

    # --- Doppler: static vs dynamic paths --------------------------------------
    fd_lo, fd_hi = cfg.chan.maxDopplerRange
    fDmax = fd_lo + rng.random() * (fd_hi - fd_lo)
    dynSet = cfg.chan.dynamicFractionSet
    dynFrac = float(dynSet[rng.integers(len(dynSet))])
    isDyn = rng.random(P) < dynFrac
    nu = np.zeros(P)
    nu[isDyn] = fDmax * np.cos(2 * np.pi * rng.random(int(isDyn.sum())))

    # --- complex path gains ----------------------------------------------------
    g = np.sqrt(powLin / 2) * (rng.standard_normal(P) + 1j * rng.standard_normal(P))   # Rayleigh taps
    if isLOS:
        g[0] = np.sqrt(powLin[0]) * np.exp(1j * 2 * np.pi * rng.random())               # specular LOS tap
        KfactorDB = 10 * np.log10(powLin[0] / powLin[1:].sum())
    else:
        KfactorDB = -np.inf
    g = g / np.sqrt(powLin.sum())

    ch = Struct(profile=profile, delaySpread=ds, fDmax=fDmax, dynFraction=dynFrac, isLOS=isLOS,
                KfactorDB=KfactorDB, tau=tau, nu=nu, gain=g, isDynamic=isDyn,
                tauMax=float(tau.max()), nuMax=float(np.abs(nu).max()))
    assert ch.tauMax < cfg.sys.Tcp, "generate_channel: maximum delay exceeds the cyclic prefix."
    return ch


def _get_delay_profile(profile: str, use_standard: bool):
    """Normalised (RMS delay spread = 1) tapped-delay-line profile."""
    isLOS = profile.upper() in ("TDL-D", "TDL-E")
    if use_standard and profile.upper() in _TDL:
        d, p_db = _TDL[profile.upper()]
        tauN = np.asarray(d, dtype=float)
        powLin = 10 ** (np.asarray(p_db, dtype=float) / 10)
    else:
        # Fallback: 12-tap exponential power-delay profile (decay constant = 1).
        tauN = np.array([0, 0.2, 0.45, 0.7, 1.0, 1.3, 1.7, 2.1, 2.6, 3.2, 4.0, 5.0])
        powLin = np.exp(-tauN)
        if isLOS:
            powLin[0] *= 10.0                 # ~10 dB specular first tap

    # Rescale so the profile's RMS delay spread is exactly 1.
    p = powLin / powLin.sum()
    mu = np.sum(p * tauN)
    rms = np.sqrt(np.sum(p * (tauN - mu) ** 2))
    return tauN / rms, powLin, isLOS
