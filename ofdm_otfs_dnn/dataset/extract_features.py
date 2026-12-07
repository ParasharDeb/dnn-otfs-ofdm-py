import numpy as np


def extract_features(cfg, obs, snr_dB):
    """Compact, physically meaningful DNN input vector from the observations.

    x, names = extract_features(cfg, obs, snr_dB)      x : [F] float

    Why compact statistics instead of the raw K x N complex CSI tensor?
      * The optimal split depends on channel STATISTICS (SNR, frequency
        selectivity, Doppler/ICI level, static-vs-dynamic power, delay spread,
        sensing scene), not on the exact phase of each coefficient.
      * Every feature is an estimable second-order statistic of Hest or a radar
        measurement; none uses hidden simulator parameters.
      * 16 sub-band gains keep the coarse frequency profile (band plan is
        contiguous: OFDM low, OTFS high).
    """
    K = cfg.sys.N_total
    N = cfg.sys.Nsym
    H = obs.Hest                                   # K x N
    p = np.abs(H) ** 2
    pm = p.mean()

    f = {}
    # ---- link quality --------------------------------------------------------
    f["snr_dB"] = snr_dB
    f["meanGain_dB"] = 10 * np.log10(pm)
    f["freqSelectivity"] = np.mean(np.std(p, axis=0, ddof=1)) / pm
    f["timeSelectivity"] = np.mean(np.std(p, axis=1, ddof=1)) / pm

    # ---- frequency correlation (coherence bandwidth) -------------------------
    for d in cfg.csi.freqLags:
        f[f"freqCorr_lag{d}"] = abs(np.mean(H[: K - d, :] * np.conj(H[d:, :]))) / pm
    # ---- time correlation (coherence time) -----------------------------------
    for d in cfg.csi.timeLags:
        f[f"timeCorr_lag{d}"] = abs(np.mean(H[:, : N - d] * np.conj(H[:, d:]))) / pm

    # ---- power-delay profile -------------------------------------------------
    pdp = np.mean(np.abs(np.fft.ifft(H, axis=0)) ** 2, axis=1)[: K // 4]
    tAx = np.arange(K // 4) / (K * cfg.sys.scs)
    pp = pdp / pdp.sum()
    mu = np.sum(pp * tAx)
    f["rmsDelaySpread_us"] = np.sqrt(np.sum(pp * (tAx - mu) ** 2)) * 1e6
    f["pdpPeakRatio"] = pdp.max() / pdp.sum()

    # ---- Doppler power spectrum ----------------------------------------------
    S = np.fft.fftshift(np.mean(np.abs(np.fft.fft(H, axis=1)) ** 2, axis=0))
    fAx = (np.arange(N) - N // 2) / (N * cfg.sys.Tsym)
    Sn = S / S.sum()
    f["staticPowerFraction"] = Sn[fAx == 0][0]
    f["rmsDopplerSpread_Hz"] = np.sqrt(np.sum(Sn * fAx ** 2))
    f["iciRatio_dB"] = obs.iciRatio_dB

    # ---- coarse frequency profile --------------------------------------------
    nb = cfg.csi.numSubbands
    pb = p.mean(axis=1).reshape(nb, K // nb).mean(axis=1)
    for b in range(nb):
        f[f"subbandGain{b + 1:02d}_dB"] = 10 * np.log10(pb[b])

    # ---- sensing-scene observations ------------------------------------------
    r = obs.radar
    f["tgtSNR_dB"] = r.targetSNR_dB
    f["tgtDoppler_Hz"] = r.targetDoppler
    f["staticCNR_dB"] = r.staticCNR_dB
    f["numMovers"] = r.numMovers
    f["moverSNR_dB"] = r.moverSNR_dB
    f["moverTotal_dB"] = r.moverTotal_dB
    f["moverDelaySep_us"] = r.moverDelaySep_us
    f["moverDopplerSep_Hz"] = r.moverDopplerSep

    names = list(f.keys())
    x = np.array([float(v) for v in f.values()])
    bad = [n for n, v in zip(names, x) if not np.isfinite(v)]
    assert not bad, f"extract_features: non-finite feature(s): {', '.join(bad)}"
    return x, names
