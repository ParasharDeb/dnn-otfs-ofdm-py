import numpy as np

from ..config import Struct


def generate_clutter(cfg, rng: np.random.Generator) -> Struct:
    """Draw one monostatic sensing scene: target of interest + clutter.

    The ISAC base station transmits the OFDM/OTFS frame and listens to its own
    echoes (monostatic radar, full-duplex assumed).  The scene contains
      * target of interest : small, weakly reflecting object (UAV/pedestrian/cyclist)
      * static clutter     : ground/buildings at zero Doppler, total CNR per RE
      * dynamic clutter    : 0..numMoversMax moving vehicles that leak into the
                             target's delay-Doppler cell

    Echo SNR per resource element (RE) from the radar range equation:
        SNR_RE = (Pt/K) * Tu * G^2 * lambda^2 * sigma / ((4*pi)^3 * R^4 * k*T0*F*L)
    Monostatic geometry: delay = 2R/c, Doppler = 2*v_r*fc/c.  Echo delays are
    limited to 90 % of the cyclic prefix.

    Output fields:
      target.{range, velocity, rcs_dBsm, tau, nu, snr}  (snr linear, per RE)
      movers.{range, velocity, rcs_dBsm, tau, nu, snr}  (arrays)
      staticCNR_dB, residualCNR_dB
    """
    c = cfg.const.c
    fc = cfg.sys.fc
    Rmin = cfg.sens.targetRangeMin
    Rmax = 0.9 * c * cfg.sys.Tcp / 2

    # --- target of interest ----------------------------------------------------
    t = Struct()
    t.range = Rmin + rng.random() * (Rmax - Rmin)
    t.velocity = (2 * rng.random() - 1) * cfg.sens.targetSpeedMax
    t.rcs_dBsm = _uniform_in(rng, cfg.sens.targetRCSRange_dBsm)
    t.tau = 2 * t.range / c
    t.nu = 2 * t.velocity * fc / c
    t.snr = float(_radar_echo_snr(cfg, t.rcs_dBsm, t.range))

    # --- dynamic clutter (moving vehicles) -------------------------------------
    nMov = int(rng.integers(0, cfg.sens.numMoversMax + 1))
    m = Struct()
    m.range = Rmin + rng.random(nMov) * (Rmax - Rmin)
    m.velocity = (2 * rng.random(nMov) - 1) * cfg.sens.moverSpeedMax
    lo, hi = cfg.sens.moverRCSRange_dBsm
    m.rcs_dBsm = lo + rng.random(nMov) * (hi - lo)
    m.tau = 2 * m.range / c
    m.nu = 2 * m.velocity * fc / c
    m.snr = _radar_echo_snr(cfg, m.rcs_dBsm, m.range)

    # --- static clutter --------------------------------------------------------
    # Zero-Doppler clutter is removed by slow-time mean subtraction (MTI); the
    # imperfectly cancelled residual is modelled as white noise.
    scene = Struct()
    scene.staticCNR_dB = _uniform_in(rng, cfg.sens.staticCNRRange_dB)
    scene.residualCNR_dB = scene.staticCNR_dB - cfg.sens.clutterCancellation_dB
    scene.target = t
    scene.movers = m
    return scene


def _radar_echo_snr(cfg, rcs_dBsm, R):
    """Per-resource-element echo SNR (linear) from the radar equation."""
    s = cfg.sens
    lam = cfg.const.c / cfg.sys.fc
    G = 10 ** (s.antennaGain_dBi / 10)
    F = 10 ** (s.noiseFigure_dB / 10)
    L = 10 ** (s.systemLoss_dB / 10)
    PtRE = s.Pt_W / cfg.sys.N_total            # power per subcarrier
    Tu = 1 / cfg.sys.scs                       # coherent integration time of one RE
    sigma = 10 ** (np.asarray(rcs_dBsm) / 10)
    R = np.asarray(R)
    return PtRE * Tu * G ** 2 * lam ** 2 * sigma / ((4 * np.pi) ** 3 * R ** 4 * cfg.const.kB * s.T0 * F * L)


def _uniform_in(rng, rng_range):
    return rng_range[0] + rng.random() * (rng_range[1] - rng_range[0])
