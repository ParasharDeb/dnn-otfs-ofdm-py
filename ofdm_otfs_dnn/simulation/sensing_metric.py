import numpy as np

from ..config import Struct
from ..utils.dirichlet_kernel import dirichlet_kernel


def sensing_metric(cfg, scene, M: int) -> Struct:
    """Detection performance of the monostatic radar that uses the OTFS sub-band.

    M = number of OTFS subcarriers (0..K).

    ASSUMPTIONS
    A1  Sensing uses the OTFS sub-band only.
    A2  The radar knows the transmitted symbols (reciprocal filtering + 2-D DFT
        -> delay-Doppler map; delay resolution 1/(M*scs), Doppler 1/(N*Tsym)).
    A3  Static clutter removed by slow-time mean subtraction; the notch also
        attenuates the target by g(nu) = 1 - |D_N(nu*N*Tsym)|^2.
    A4  Moving clutter leaks into the target cell through 2-D DFT sidelobes.
    A5  Swerling-I target, square-law detector:  Pd = Pfa^(1/(1+SINR)).

    SINR = M*N*SNR_t*g(nu_t) / (1 + CNR_res + M*N*sum_i SNR_i g(nu_i)|D_M(dl_i)|^2|D_N(dk_i)|^2)

    Output: Pd, sinr_dB, rangeResolution_m, processingGain_dB
    """
    N = cfg.sys.Nsym
    Tsym = cfg.sys.Tsym
    scs = cfg.sys.scs
    s = Struct()
    if M <= 0:
        s.Pd, s.sinr_dB, s.rangeResolution_m, s.processingGain_dB = 0.0, -np.inf, np.inf, -np.inf
        return s

    def notch_gain(nu):
        return 1 - np.abs(dirichlet_kernel(np.asarray(nu) * N * Tsym, N)) ** 2

    t = scene.target
    mv = scene.movers
    leak = 0.0
    if mv.snr.size > 0:
        dl = (mv.tau - t.tau) * M * scs
        dk = (mv.nu - t.nu) * N * Tsym
        leak = float(np.sum(mv.snr * notch_gain(mv.nu)
                            * np.abs(dirichlet_kernel(dl, M)) ** 2
                            * np.abs(dirichlet_kernel(dk, N)) ** 2))

    cnrRes = 10 ** (scene.residualCNR_dB / 10)
    G = M * N                                           # coherent processing gain
    sinr = float(G * t.snr * notch_gain(t.nu) / (1 + cnrRes + G * leak))

    s.Pd = cfg.sens.Pfa ** (1 / (1 + sinr))
    s.sinr_dB = 10 * np.log10(sinr) if sinr > 0 else -np.inf
    s.rangeResolution_m = cfg.const.c / (2 * M * scs)
    s.processingGain_dB = 10 * np.log10(G)
    return s
