import numpy as np

from ..config import Struct


def calculate_metrics(results, cfg) -> Struct:
    """Allocation accuracy and performance gaps: DNN and baselines vs. optimum.

    Allocation accuracy (DNN vs exhaustive-search label): exactMatch_pct,
    within1_pct (|error| <= 1 step), within2_pct, MAE, RMSE (subcarriers).
    Performance (every rule vs the optimum, test-set mean): scoreRegret,
    scorePctOfOpt, SE/dSE_pct, BER/dBER, Pd/dPd.
    Also returns per-SNR tables (summary.bySNR) used by the plots.
    """
    opt = results.optimal
    step = cfg.alloc.step
    err = results.dnn.nOFDM - opt.nOFDM

    S = Struct()
    S.exactMatch_pct = 100 * np.mean(err == 0)
    S.within1_pct = 100 * np.mean(np.abs(err) <= step)
    S.within2_pct = 100 * np.mean(np.abs(err) <= 2 * step)
    S.MAE_subcarriers = float(np.mean(np.abs(err)))
    S.RMSE_subcarriers = float(np.sqrt(np.mean(err ** 2)))
    S.allocError = err

    S.rules = Struct()
    for r in results.ruleNames:
        R = getattr(results, r)
        s = Struct()
        s.score = R.score.mean()
        s.scoreRegret = np.mean(opt.score - R.score)
        s.scorePctOfOpt = 100 * R.score.mean() / opt.score.mean()
        s.SE = R.SE.mean()
        s.dSE_pct = 100 * (R.SE.mean() - opt.SE.mean()) / opt.SE.mean()
        s.BER = R.BER.mean()
        s.dBER = R.BER.mean() - opt.BER.mean()
        s.Pd = R.Pd.mean()
        s.dPd = R.Pd.mean() - opt.Pd.mean()
        s.exactMatch_pct = 100 * np.mean(R.idx == opt.idx)
        setattr(S.rules, r, s)

    # ------------------------------------------------------------ per-SNR breakdown
    snrs = np.unique(results.snr_dB)
    S.bySNR = Struct(snr_dB=snrs)
    for r in results.ruleNames:
        R = getattr(results, r)
        t = Struct(**{k: np.zeros(snrs.size) for k in ("SE", "BER", "Pd", "score", "nOFDM")})
        for i, s in enumerate(snrs):
            m = results.snr_dB == s
            t.SE[i], t.BER[i], t.Pd[i] = R.SE[m].mean(), R.BER[m].mean(), R.Pd[m].mean()
            t.score[i], t.nOFDM[i] = R.score[m].mean(), R.nOFDM[m].mean()
        setattr(S.bySNR, r, t)
    S.bySNR.exactMatch_pct = np.array([100 * np.mean(err[results.snr_dB == s] == 0) for s in snrs])

    # ------------------------------------------------------------ console report
    print(f"\n=================== TEST-SET RESULTS ({results.numTest} samples) ===================")
    print("Allocation accuracy (DNN vs exhaustive search):")
    print(f"  exact match            : {S.exactMatch_pct:6.2f} %")
    print(f"  within +-{step} subcarriers : {S.within1_pct:6.2f} %")
    print(f"  within +-{2 * step} subcarriers: {S.within2_pct:6.2f} %")
    print(f"  MAE / RMSE             : {S.MAE_subcarriers:.2f} / {S.RMSE_subcarriers:.2f} subcarriers\n")
    print(f"{'Rule':<10} {'Score':>8} {'%ofOpt':>9} {'SE':>9} {'dSE%':>8} {'BER':>10} {'Pd':>7} {'dPd':>8}")
    for r in results.ruleNames:
        s = getattr(S.rules, r)
        print(f"{r:<10} {s.score:8.4f} {s.scorePctOfOpt:8.2f}% {s.SE:9.3f} {s.dSE_pct:+7.2f}% "
              f"{s.BER:10.2e} {s.Pd:7.3f} {s.dPd:+8.3f}")
    print(f"(bestFixed = N_OFDM {results.bestFixedNofdm}, chosen on the training set)")
    print("=====================================================================")
    return S
