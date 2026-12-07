"""All project figures (PNG) in cfg.paths.plots.

  01  CSI / channel representation (TF magnitude, ICI matrix)
  02  Distribution of the optimal OFDM allocation (+ vs SNR and Doppler)
  03  Training and validation loss
  04  Validation performance during training
  05  Predicted vs actual N_OFDM (row-normalised confusion matrix)
  06  Allocation error histogram
  07  BER vs SNR             (optimal, DNN, fixed baselines)
  08  Spectral efficiency vs SNR
  09  DNN vs exhaustive search (score per SNR, regret CDF, % of optimum)
  10  Computation time comparison
  11  Performance vs computation-time trade-off
  12  Detection probability vs target echo SNR
  13  Mean allocation vs Doppler: optimal vs DNN
"""
import os
import re

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from ..utils.plotting import plt, save_figure, style_axes
from ..utils.regenerate_sample import regenerate_sample


def _mean(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()) if x.size else np.nan


def _pctl(x, p):
    """Percentiles by nearest rank (same as the MATLAB helper)."""
    x = np.sort(np.ravel(x))
    p = np.atleast_1d(p)
    i = np.clip(np.round(p / 100 * x.size).astype(int), 1, x.size) - 1
    return x[i]


def _rule_styles(bestFixedNofdm):
    sty = dict(
        optimal=dict(name="Optimal (exhaustive search)", short="Optimal", col=(0, 0, 0), ls="-o", lw=2.2),
        dnn=dict(name="DNN prediction", short="DNN", col=(0.85, 0.1, 0.1), ls="--s", lw=2.0),
        bestFixed=dict(name=f"Best fixed split ($N_{{OFDM}}$={bestFixedNofdm})", short="Best fixed",
                       col=(0.49, 0.18, 0.56), ls=":d", lw=1.6),
        allOTFS=dict(name="All OTFS ($N_{OFDM}$=0)", short="All OTFS", col=(0, 0.45, 0.74), ls="-.^", lw=1.4),
        allOFDM=dict(name="All OFDM ($N_{OFDM}$=128)", short="All OFDM", col=(0.47, 0.67, 0.19), ls="-.v", lw=1.4),
        half=dict(name="Half/half (64/64)", short="64/64", col=(0.6, 0.6, 0.6), ls=":x", lw=1.4),
    )
    order = ["optimal", "dnn", "bestFixed", "allOTFS", "allOFDM", "half"]
    return sty, order


def _new_fig(w, h, nrows=1, ncols=1):
    fig, ax = plt.subplots(nrows, ncols, figsize=(w / 100, h / 100), constrained_layout=True)
    return fig, ax


def plot_results(cfg, ds, data, model, results, summary, timing) -> None:
    os.makedirs(cfg.paths.plots, exist_ok=True)
    cand = ds.candidates
    K = cfg.sys.N_total
    N = cfg.sys.Nsym
    sty, order = _rule_styles(results.bestFixedNofdm)

    # ------------------------------------------------------------ 01 CSI representation
    mob = ds.meta.fDmax * ds.meta.dynFraction
    iLow = int(np.argmin(mob + 1e6 * (ds.meta.snr_dB < 20)))      # static, high SNR
    iHigh = int(np.argmax(mob - 1e6 * (ds.meta.snr_dB < 20)))     # strongly dynamic, high SNR
    sL = regenerate_sample(cfg, int(ds.meta.sampleId[iLow]))
    sH = regenerate_sample(cfg, int(ds.meta.sampleId[iHigh]))
    fig, axs = _new_fig(1150, 820, 2, 2)
    for ax, s, kind in ((axs[0, 0], sL, "static"), (axs[0, 1], sH, "dynamic")):
        im = ax.imshow(20 * np.log10(np.abs(s.obs.Hest)), origin="lower", aspect="auto",
                       extent=[0.5, N + 0.5, 0.5, K + 0.5], cmap="viridis")
        fig.colorbar(im, ax=ax, label="|H| (dB)")
        style_axes(ax, "OFDM symbol index", "Subcarrier index",
                   f"Estimated CSI |H(k,n)|: {kind} ($f_D$={s.ch.fDmax:.0f} Hz, {100 * s.ch.dynFraction:.0f}% moving)")
    ax = axs[1, 0]
    Hm = 20 * np.log10(np.abs(sH.H[0]) + 1e-12)
    im = ax.imshow(Hm, origin="upper", aspect="equal", extent=[0.5, K + 0.5, K + 0.5, 0.5],
                   vmin=Hm.max() - 50, vmax=Hm.max(), cmap="viridis")
    fig.colorbar(im, ax=ax, label="|H(k,j)| (dB)")
    style_axes(ax, "Transmit subcarrier j", "Receive subcarrier k",
               "TF channel matrix of symbol 1 (dynamic case): off-diagonal = ICI")
    ax = axs[1, 1]

    def ici_db(H0):
        return 10 * np.log10(np.mean(np.sum(np.abs(H0) ** 2, axis=1) - np.abs(np.diag(H0)) ** 2) + 1e-12)

    iciL, iciH = ici_db(sL.H[0]), ici_db(sH.H[0])
    ax.plot(np.arange(1, K + 1), 20 * np.log10(np.abs(np.diag(sL.H[0]))), lw=1.5, label=f"static (ICI {iciL:.0f} dB)")
    ax.plot(np.arange(1, K + 1), 20 * np.log10(np.abs(np.diag(sH.H[0]))), lw=1.5, label=f"dynamic (ICI {iciH:.0f} dB)")
    ax.axhline(iciH, ls="--", lw=1.2, color="k")
    ax.text(2, iciH, f"ICI power, dynamic: {iciH:.1f} dB", va="bottom", fontsize=9)
    style_axes(ax, "Subcarrier index", "Channel gain (dB)", "Frequency response, symbol 1 (true CSI)")
    ax.legend(loc="lower left")
    save_figure(fig, cfg, "01_csi_representation")

    # ------------------------------------------------------------ 02 label distribution
    fig, axs = _new_fig(1150, 450, 1, 2)
    ax = axs[0]
    cnt = np.bincount(data.labelIdx, minlength=cand.size)
    ax.bar(cand, 100 * cnt / cnt.sum(), width=0.8 * cfg.alloc.step, color=(0.2, 0.45, 0.75))
    style_axes(ax, "Optimal $N_{OFDM}$ (subcarriers)  [$N_{OTFS}$ = 128 - $N_{OFDM}$]", "Share of samples (%)",
               f"Exhaustive-search labels ({data.labelIdx.size} samples)")
    ax.set_xticks(cand[::2])
    ax = axs[1]
    edges = [0, 500, 1500, np.inf]
    lbl = ["$f_D$ < 500 Hz", "500-1500 Hz", "$f_D$ > 1500 Hz"]
    snrs = np.unique(ds.meta.snr_dB)
    nOpt = cand[data.labelIdx]
    for b in range(3):
        m = (ds.meta.fDmax >= edges[b]) & (ds.meta.fDmax < edges[b + 1]) & (ds.meta.dynFraction > 0)
        ax.plot(snrs, [_mean(nOpt[m & (ds.meta.snr_dB == s)]) for s in snrs], "-o", lw=1.6, ms=6, label=lbl[b])
    ax.plot(snrs, [_mean(nOpt[(ds.meta.dynFraction == 0) & (ds.meta.snr_dB == s)]) for s in snrs], "k--s",
            lw=1.6, ms=6, label="static channel (no moving paths)")
    style_axes(ax, "SNR (dB)", "Mean optimal $N_{OFDM}$ (subcarriers)", "Optimal OFDM share vs SNR and Doppler")
    ax.legend(loc="best")
    ax.set_ylim(0, K)
    save_figure(fig, cfg, "02_optimal_allocation_distribution")

    # ------------------------------------------------------------ 03 / 04 training curves
    h = model.history
    fig, ax = _new_fig(900, 480)
    ax.plot(h.iteration, h.trainLoss, color=(0.6, 0.75, 0.95), lw=0.8, label="training (per mini-batch)")
    w = max(5, round(len(h.iteration) / 50))
    ma = np.convolve(h.trainLoss, np.ones(w) / w, mode="valid")
    ax.plot(np.asarray(h.iteration)[w // 2: w // 2 + ma.size], ma, color=(0, 0.3, 0.8), lw=1.8,
            label="training (moving average)")
    ax.plot(h.valIteration, h.valLoss, "r-o", lw=1.6, ms=4, mfc="r", label="validation")
    lossName = "Cross-entropy loss" if model.mode == "classification" else "MSE loss (normalised $N_{OFDM}$)"
    style_axes(ax, "Iteration (mini-batch)", lossName, "Training and validation loss")
    ax.legend(loc="upper right")
    save_figure(fig, cfg, "03_training_validation_loss")

    fig, ax = _new_fig(900, 480)
    ax.plot(h.valIteration, h.valMetric, "r-o", lw=1.6, ms=4, mfc="r")
    style_axes(ax, "Iteration (mini-batch)", h.metricName, "Validation performance during training")
    save_figure(fig, cfg, "04_validation_performance")

    # ------------------------------------------------------------ 05 predicted vs actual
    A = cand.size
    C = np.zeros((A, A))
    np.add.at(C, (results.optimal.idx, results.dnn.idx), 1)
    Cn = 100 * C / np.maximum(C.sum(axis=1, keepdims=True), 1)
    fig, ax = _new_fig(760, 660)
    cmap = LinearSegmentedColormap.from_list("blues", [(1, 1, 1), (0.05, 0.3, 0.65)])
    st = cfg.alloc.step
    im = ax.imshow(Cn, origin="lower", cmap=cmap, vmin=0, vmax=100,
                   extent=[-st / 2, K + st / 2, -st / 2, K + st / 2])
    fig.colorbar(im, ax=ax, label="Share of true class (%)")
    ax.plot([0, K], [0, K], "r--", lw=1.2)
    style_axes(ax, "Predicted $N_{OFDM}$ (subcarriers)", "Optimal $N_{OFDM}$ (subcarriers)",
               f"DNN vs exhaustive search (exact {summary.exactMatch_pct:.1f}%, "
               f"within $\\pm${st}: {summary.within1_pct:.1f}%)")
    ax.set_xticks(cand[::2])
    ax.set_yticks(cand[::2])
    save_figure(fig, cfg, "05_predicted_vs_actual")

    # ------------------------------------------------------------ 06 allocation error
    fig, ax = _new_fig(820, 460)
    bins = np.arange(-K - st / 2, K + st / 2 + 1e-9, st)
    wts = np.full(summary.allocError.size, 100 / summary.allocError.size)
    ax.hist(summary.allocError, bins=bins, weights=wts, color=(0.85, 0.33, 0.1), edgecolor="k", lw=0.4)
    style_axes(ax, "Allocation error $N_{OFDM}^{DNN} - N_{OFDM}^{opt}$ (subcarriers)", "Share of test samples (%)",
               f"Allocation error (MAE {summary.MAE_subcarriers:.1f}, RMSE {summary.RMSE_subcarriers:.1f} subcarriers)")
    save_figure(fig, cfg, "06_allocation_error_histogram")

    # ------------------------------------------------------------ 07 / 08 BER & SE vs SNR
    bs = summary.bySNR
    for kind in ("BER", "SE"):
        fig, ax = _new_fig(820, 520)
        for r in order:
            s = sty[r]
            ax.plot(bs.snr_dB, getattr(getattr(bs, r), kind), s["ls"], color=s["col"], lw=s["lw"], ms=7,
                    label=s["name"])
        if kind == "BER":
            ax.set_yscale("log")
            style_axes(ax, "SNR per resource element (dB)", "Uncoded BER (bit-weighted, both waveforms)",
                       f"BER vs SNR ({cfg.sys.qamOrder}-QAM, test set)")
            name = "07_ber_vs_snr"
        else:
            style_axes(ax, "SNR per resource element (dB)", "Spectral efficiency (bit/s/Hz)",
                       "Spectral efficiency vs SNR (test set, incl. pilot + CP overhead)")
            name = "08_spectral_efficiency_vs_snr"
        ax.legend(loc="best")
        save_figure(fig, cfg, name)

    # ------------------------------------------------------------ 09 DNN vs exhaustive
    fig, axs = _new_fig(1300, 440, 1, 3)
    ax = axs[0]
    for r in ("optimal", "dnn", "bestFixed", "allOTFS"):
        s = sty[r]
        ax.plot(bs.snr_dB, getattr(bs, r).score, s["ls"], color=s["col"], lw=s["lw"], ms=7, label=s["name"])
    style_axes(ax, "SNR (dB)", "Mean objective score", "Objective score vs SNR")
    ax.legend(loc="best", fontsize=8)
    ax = axs[1]
    for r in ("dnn", "bestFixed", "allOTFS", "allOFDM"):
        s = sty[r]
        reg = np.sort(results.optimal.score - getattr(results, r).score)
        ax.plot(reg, np.arange(1, reg.size + 1) / reg.size, re.sub(r"[osd^vx]", "", s["ls"]), color=s["col"],
                lw=1.8, label=s["name"])
    style_axes(ax, "Score regret  (score$_{opt}$ - score)", "Empirical CDF", "Regret distribution (test set)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(0, max(0.3, float(_pctl(results.optimal.score - results.allOFDM.score, 95)[0])))
    ax = axs[2]
    pct = np.array([getattr(summary.rules, r).scorePctOfOpt for r in order])
    ax.bar([sty[r]["short"] for r in order], pct, color=[sty[r]["col"] for r in order])
    for i, p in enumerate(pct):
        ax.text(i, p, f"{p:.1f}%", ha="center", va="bottom", fontsize=10)
    style_axes(ax, "", "Mean score (% of optimal)", "Performance relative to exhaustive search")
    ax.set_ylim(min(0, pct.min()), 110)
    ax.tick_params(axis="x", rotation=30)
    save_figure(fig, cfg, "09_dnn_vs_exhaustive")

    # ------------------------------------------------------------ 10 computation time
    fig, ax = _new_fig(820, 480)
    lab = ["Exhaustive search", "DNN total", "DNN features", "DNN inference", "DNN batched/sample"]
    val = [timing.exhaustive_ms, timing.dnnTotal_ms, timing.dnnFeatures_ms, timing.dnnInference_ms,
           timing.dnnBatchPerSample_ms]
    cols = [(0.3, 0.3, 0.3), (0.85, 0.15, 0.15), (0.95, 0.6, 0.6), (0.95, 0.6, 0.6), (0.95, 0.75, 0.75)]
    ax.bar(lab, val, color=cols)
    ax.set_yscale("log")
    for i, v in enumerate(val):
        ax.text(i, v, f"{v:.3g} ms", ha="center", va="bottom", fontsize=10)
    style_axes(ax, "", "Time per allocation decision (ms, log scale)",
               f"Computation time (speed-up {timing.speedup:.0f}x, mean of {timing.numSamples} decisions)")
    ax.tick_params(axis="x", rotation=20)
    save_figure(fig, cfg, "10_inference_time_comparison")

    # ------------------------------------------------------------ 11 trade-off
    fig, ax = _new_fig(860, 520)
    tr = timing.tradeoff
    tMin = np.nanmin([t["time_ms"] for t in tr]) / 10
    for t in tr:
        x = tMin if np.isnan(t["time_ms"]) else t["time_ms"]
        if t["name"].startswith("DNN"):
            c, mk, ms = sty["dnn"]["col"], "*", 16
        elif t["name"].startswith("Best"):
            c, mk, ms = sty["bestFixed"]["col"], "D", 10
        else:
            c, mk, ms = (0.3, 0.3, 0.3), "o", 9
        ax.plot(x, t["pctOfOpt"], mk, color=c, mfc=c, ms=ms, ls="none", label=t["name"].replace("N_OFDM", "$N_{OFDM}$"))
    srch = [t for t in tr if t["name"].startswith("Search")]
    ax.plot([t["time_ms"] for t in srch], [t["pctOfOpt"] for t in srch], "-", color=(0.5, 0.5, 0.5))
    ax.set_xscale("log")
    style_axes(ax, "Computation time per decision (ms, log scale; fixed split plotted at left edge)",
               "Mean score (% of full exhaustive search)", "Performance vs computation time")
    ax.legend(loc="lower right")
    save_figure(fig, cfg, "11_performance_vs_time_tradeoff")

    # ------------------------------------------------------------ 12 sensing
    fig, ax = _new_fig(820, 500)
    tg = results.meta.tgtSNR_dB
    be = _pctl(tg, np.arange(0, 101, 10))
    bc = (be[:-1] + be[1:]) / 2
    for r in order:
        s = sty[r]
        Pd = getattr(results, r).Pd
        y = [_mean(Pd[(tg >= be[i]) & (tg <= be[i + 1])]) for i in range(bc.size)]
        ax.plot(bc, y, s["ls"], color=s["col"], lw=s["lw"], ms=7, label=s["name"])
    style_axes(ax, "Target echo SNR per resource element (dB)", f"Detection probability ($P_{{fa}}$ = {cfg.sens.Pfa:g})",
               "Sensing: detection probability of the target (OTFS sub-band radar)")
    ax.legend(loc="upper left")
    ax.set_ylim(0, 1)
    save_figure(fig, cfg, "12_detection_probability")

    # ------------------------------------------------------------ 13 allocation vs Doppler
    fig, ax = _new_fig(820, 480)
    fd = results.meta.fDmax * (results.meta.dynFraction > 0)
    fe = np.linspace(0, cfg.chan.maxDopplerRange[1], 9)
    fcn = (fe[:-1] + fe[1:]) / 2
    yo = [_mean(results.optimal.nOFDM[(fd >= fe[i]) & (fd < fe[i + 1])]) for i in range(fcn.size)]
    yd = [_mean(results.dnn.nOFDM[(fd >= fe[i]) & (fd < fe[i + 1])]) for i in range(fcn.size)]
    ax.plot(fcn, yo, sty["optimal"]["ls"], color=sty["optimal"]["col"], lw=2, ms=7, label="Optimal (exhaustive)")
    ax.plot(fcn, yd, sty["dnn"]["ls"], color=sty["dnn"]["col"], lw=2, ms=7, label="DNN prediction")
    style_axes(ax, "Maximum Doppler of moving paths $f_D$ (Hz)", "Mean $N_{OFDM}$ (subcarriers)",
               "Learned trend: OFDM share vs mobility (test set)")
    ax.legend(loc="best")
    ax.set_ylim(0, K)
    save_figure(fig, cfg, "13_allocation_vs_doppler")

    print(f"Saved figures to {cfg.paths.plots}")
