import numpy as np

from ..config import Struct


def estimate_csi(cfg, H: np.ndarray, noiseVar: float, scene, rng: np.random.Generator) -> Struct:
    """Imperfect channel/scene OBSERVATIONS that the DNN is allowed to see.

    * true channel H (compute_tf_channel) -> used ONLY by the exhaustive search
      (genie labels) and by performance evaluation;
    * obs (this function) -> noisy measurements a real transmitter could obtain
      from a full-band sounding frame and from the previous radar frame.

    Communication CSI (complex, K x N):
        Hest[k, n] = H[n, k, k] + e[k, n],   e ~ CN(0, noiseVar / 10^(boost/10))

    ICI measurement: on null subcarriers (every nullSpacing-th tone, random QPSK
    on all others) the received power is pure ICI + noise.

    Radar observations (previous frame, full band): target SNR, |Doppler|,
    static CNR and the strongest moving clutter, with measurement errors.
    """
    K = cfg.sys.N_total
    N = cfg.sys.Nsym
    obs = Struct()

    # ---------------- communication CSI -------------------------------------
    Htrue = np.diagonal(H, axis1=1, axis2=2).T                     # K x N
    estVar = noiseVar / 10 ** (cfg.csi.pilotBoost_dB / 10)
    obs.Hest = Htrue + np.sqrt(estVar / 2) * (rng.standard_normal((K, N)) + 1j * rng.standard_normal((K, N)))
    obs.estErrVar = estVar

    # ---------------- ICI measurement on null tones --------------------------
    nullIdx = np.arange(0, K, cfg.csi.nullSpacing)
    nn = nullIdx.size
    iciPow = np.zeros((nn, N))
    for n in range(N):
        x = (np.sign(rng.standard_normal(K)) + 1j * np.sign(rng.standard_normal(K))) / np.sqrt(2)
        x[nullIdx] = 0
        w = np.sqrt(noiseVar / 2) * (rng.standard_normal(nn) + 1j * rng.standard_normal(nn))
        y = H[n, nullIdx, :] @ x + w
        iciPow[:, n] = np.abs(y) ** 2
    iciEst = max(iciPow.mean() - noiseVar, 1e-6 * noiseVar)
    obs.iciRatio_dB = 10 * np.log10(iciEst / np.mean(np.abs(obs.Hest) ** 2))

    # ---------------- radar-side observations --------------------------------
    t = scene.target
    mv = scene.movers
    eDb = cfg.csi.radarPowerErr_dB
    dRes = 1 / (N * cfg.sys.Tsym)                    # Doppler resolution [Hz]
    tRes = 1 / (K * cfg.sys.scs)                     # delay resolution [s]

    r = Struct()
    r.targetSNR_dB = 10 * np.log10(t.snr) + eDb * rng.standard_normal()
    r.targetDoppler = abs(t.nu + dRes / np.sqrt(12) * rng.standard_normal())
    r.staticCNR_dB = scene.staticCNR_dB + eDb * rng.standard_normal()

    # Movers are only observable if detectable in the full-band map.
    gFull = K * N
    detThr = 10 ** (cfg.csi.moverDetectThreshold_dB / 10)
    vis = mv.snr * gFull > detThr
    r.numMovers = int(vis.sum())
    if r.numMovers > 0:
        mvSnr, mvTau, mvNu = mv.snr[vis], mv.tau[vis], mv.nu[vis]
        i = int(np.argmax(mvSnr))
        r.moverSNR_dB = 10 * np.log10(mvSnr[i]) + eDb * rng.standard_normal()
        r.moverTotal_dB = 10 * np.log10(mvSnr.sum()) + eDb * rng.standard_normal()
        r.moverDelaySep_us = abs(mvTau[i] - t.tau + tRes / np.sqrt(12) * rng.standard_normal()) * 1e6
        r.moverDopplerSep = abs(mvNu[i] - t.nu + dRes / np.sqrt(12) * rng.standard_normal())
    else:
        # "No mover" encoded as a very weak mover far away in delay and Doppler.
        r.moverSNR_dB = -60.0
        r.moverTotal_dB = -60.0
        r.moverDelaySep_us = cfg.sys.Tcp * 1e6
        r.moverDopplerSep = 2 * cfg.sens.moverSpeedMax * cfg.sys.fc / cfg.const.c
    obs.radar = r
    return obs
