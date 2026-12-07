import numpy as np

from ..config import Struct
from ..simulation.compute_tf_channel import compute_tf_channel
from ..simulation.evaluate_allocation import evaluate_allocation
from ..simulation.generate_channel import generate_channel
from ..simulation.generate_clutter import generate_clutter
from ..simulation.simulate_channel import simulate_channel
from ..simulation.waveforms import (generate_ofdm, generate_otfs, ofdm_demodulate, ofdm_modulate,
                                    qam_demod, sfft)
from ..utils.plotting import plt, save_figure


def validate_link_abstraction(cfg) -> Struct:
    """Bit-level Monte-Carlo check of the analytical BER used for the labels.

        bits -> QAM -> OFDM grid + OTFS (ISFFT) grid -> CP-OFDM modulator
             -> time-domain doubly-dispersive channel + AWGN (simulate_channel)
             -> CP removal + FFT -> OFDM: one-tap equaliser
                                    OTFS: joint LMMSE + SFFT + bias removal
             -> QAM demodulation -> bit errors

    Sample-aligned delays (cfg.validation.integerDelays = True) are used by
    default: with fractional delays and critical sampling (Nfft = K), band-
    limited interpolation of the CP frame adds about -23 dB of inter-symbol
    leakage that the analytical model does not contain.

    Output: snr_dB, dopplers, berSim{OFDM,OTFS}, berAna{OFDM,OTFS} ([numDopplers x numSNR]).
    """
    v = cfg.validation
    cfgV = cfg.copy()
    cfgV.chan.dynamicFractionSet = [1]               # every path moves: worst-case ICI
    a = v.nOFDM
    K, N, Mq = cfg.sys.N_total, cfg.sys.Nsym, cfg.sys.qamOrder
    M = K - a
    Ts = 1 / (cfg.sys.Nfft * cfg.sys.scs)

    nD, nS = len(v.dopplers), len(v.snr_dB)
    val = Struct(snr_dB=np.asarray(v.snr_dB), dopplers=np.asarray(v.dopplers), nOFDM=a)
    val.berSimOFDM, val.berSimOTFS, val.berAnaOFDM, val.berAnaOTFS = (np.zeros((nD, nS)) for _ in range(4))

    print(f"  Link-abstraction validation: split {a}/{M}, {v.numFrames} frames per point")
    for d in range(nD):
        cfgV.chan.maxDopplerRange = [v.dopplers[d], v.dopplers[d]]
        for si in range(nS):
            rng = np.random.default_rng(cfg.seed + 7919 * (d + 1) + (si + 1))
            nv = 10 ** (-v.snr_dB[si] / 10)
            eO = bO = eT = bT = 0
            aO = aT = 0.0
            for _ in range(v.numFrames):
                ch = generate_channel(cfgV, rng)
                if v.integerDelays:
                    ch.tau = np.round(ch.tau / Ts) * Ts
                    ch.tauMax = float(ch.tau.max())
                H = compute_tf_channel(cfgV, ch)

                # ---------- waveform-level transmission ----------------------
                txO = generate_ofdm(cfgV, a, rng)
                txT = generate_otfs(cfgV, a, rng)
                s = ofdm_modulate(cfgV, txO.Xtf + txT.Xtf)
                r = simulate_channel(cfgV, ch, s, nv, rng)
                Y = ofdm_demodulate(cfgV, r)

                # OFDM: one-tap equaliser with perfect CSI
                Hd = np.diagonal(H, axis1=1, axis2=2).T            # K x N
                Xo = Y[:a, :] / Hd[:a, :]
                bh = qam_demod(Xo.ravel(order="F"), Mq)
                eO += int(np.sum(bh != txO.bits))
                bO += txO.bits.size

                # OTFS: joint LMMSE per OFDM symbol, SFFT, remove LMMSE bias
                Hn = H[:, a:, :]                                   # N x M x K
                Gm = Hn[:, :, a:]                                  # N x M x M
                Cn = Hn @ Hn.conj().transpose(0, 2, 1) + nv * np.eye(M)
                Yt = Y[a:, :].T[:, :, None]                        # N x M x 1
                Xt = (Gm.conj().transpose(0, 2, 1) @ np.linalg.solve(Cn, Yt))[:, :, 0].T   # M x N
                F = np.fft.fft(np.eye(M)) / np.sqrt(M)
                GF = Gm @ F.conj().T
                mse = np.sum(1 - np.real(np.sum(GF.conj() * np.linalg.solve(Cn, GF), axis=1)), axis=0)
                mse = np.clip(mse / N, 1e-12, 1)
                zdd = sfft(Xt) / (1 - mse)[:, None]               # unbiased LMMSE estimate
                bh = qam_demod(zdd.ravel(order="F"), Mq)
                eT += int(np.sum(bh != txT.bits))
                bT += txT.bits.size

                # ---------- analytical prediction (same channel) --------------
                m = evaluate_allocation(cfgV, H, nv, ch, generate_clutter(cfgV, rng), a)
                aO += m.BER_OFDM
                aT += m.BER_OTFS
            val.berSimOFDM[d, si], val.berSimOTFS[d, si] = eO / bO, eT / bT
            val.berAnaOFDM[d, si], val.berAnaOTFS[d, si] = aO / v.numFrames, aT / v.numFrames
            print(f"    fD={v.dopplers[d]:5.0f} Hz SNR={v.snr_dB[si]:4.1f} dB | "
                  f"OFDM sim {val.berSimOFDM[d, si]:.2e} ana {val.berAnaOFDM[d, si]:.2e} | "
                  f"OTFS sim {val.berSimOTFS[d, si]:.2e} ana {val.berAnaOTFS[d, si]:.2e}", flush=True)

    # ------------------------------- plot -------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 5.2), constrained_layout=True)
    cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    floorB = 1e-6
    for d in range(nD):
        c, fd = cols[d % len(cols)], v.dopplers[d]
        ax.semilogy(v.snr_dB, np.maximum(val.berAnaOFDM[d], floorB), "-", color=c, lw=1.6,
                    label=f"OFDM analytical, $f_D$={fd:g} Hz")
        ax.semilogy(v.snr_dB, np.maximum(val.berSimOFDM[d], floorB), "o", color=c, mfc="none", ms=7,
                    label=f"OFDM simulated, $f_D$={fd:g} Hz")
        ax.semilogy(v.snr_dB, np.maximum(val.berAnaOTFS[d], floorB), "--", color=c, lw=1.6,
                    label=f"OTFS analytical, $f_D$={fd:g} Hz")
        ax.semilogy(v.snr_dB, np.maximum(val.berSimOTFS[d], floorB), "s", color=c, mfc="none", ms=7,
                    label=f"OTFS simulated, $f_D$={fd:g} Hz")
    ax.grid(True, which="both", alpha=0.35)
    ax.set_xlabel("SNR per resource element (dB)", fontsize=12)
    ax.set_ylabel("Uncoded bit error rate", fontsize=12)
    ax.set_title(f"Link abstraction vs. waveform simulation ({Mq}-QAM, split {a}/{M})")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_ylim(floorB, 1)
    save_figure(fig, cfg, "00_link_abstraction_validation")
    return val
