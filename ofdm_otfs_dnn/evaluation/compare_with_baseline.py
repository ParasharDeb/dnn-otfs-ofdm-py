import time
import warnings

import numpy as np

from ..config import Struct
from ..dataset.extract_features import extract_features
from ..dnn.predict_allocation import predict_allocation
from ..optimization.compute_score import compute_score
from ..simulation.compute_tf_channel import compute_tf_channel
from ..simulation.evaluate_allocation import evaluate_allocation
from ..utils.regenerate_sample import regenerate_sample


def compare_with_baseline(cfg, model, ds, data, results) -> Struct:
    """Computation time of exhaustive search vs. DNN, and the accuracy/time trade-off.

    Timed serially on cfg.eval.numTimingSamples test samples after one warm-up.
    Exhaustive search per decision = TF channel build (needs the TRUE channel)
                                     + evaluation of all candidate splits.
    DNN per decision = feature extraction + normalisation + forward pass + argmax.
    CSI acquisition itself is not timed for either.

    Coarse-search trade-off: restricting the search to multiples of 16, 32 or 64
    subcarriers costs proportionally less and loses some score (read from the
    stored metric table).
    """
    nTime = min(cfg.eval.numTimingSamples, data.idxTest.size)
    ids = data.idxTest[:nTime]
    cand = ds.candidates
    A = cand.size

    tChan = np.zeros(nTime)
    tCand = np.zeros((nTime, A))
    tFeat = np.zeros(nTime)
    tDnn = np.zeros(nTime)
    labelReproduced = np.ones(nTime, dtype=bool)

    # warm-up (first-call overheads, BER table)
    smp = regenerate_sample(cfg, int(ds.meta.sampleId[ids[0]]))
    evaluate_allocation(cfg, smp.H, smp.noiseVar, smp.ch, smp.scene, cand[0])
    predict_allocation(model, smp.x)

    print(f"Timing exhaustive search vs DNN on {nTime} test samples...")
    otfsFrac = (cfg.sys.N_total - cand) / cfg.sys.N_total
    for i in range(nTime):
        smp = regenerate_sample(cfg, int(ds.meta.sampleId[ids[i]]))

        # ---------------- exhaustive search -----------------------------------
        t0 = time.perf_counter()
        H = compute_tf_channel(cfg, smp.ch)
        tChan[i] = time.perf_counter() - t0
        SE, BER, Pd = np.zeros(A), np.zeros(A), np.zeros(A)
        for a in range(A):
            t0 = time.perf_counter()
            m = evaluate_allocation(cfg, H, smp.noiseVar, smp.ch, smp.scene, cand[a])
            tCand[i, a] = time.perf_counter() - t0
            SE[a], BER[a], Pd[a] = m.SE, m.BER, m.Pd
        sc, _ = compute_score(SE, BER, Pd, smp.snr_dB, cfg.obj, otfsFrac)
        labelReproduced[i] = int(np.argmax(sc)) == data.labelIdx[ids[i]]

        # ---------------- DNN -------------------------------------------------
        t0 = time.perf_counter()
        x, _ = extract_features(cfg, smp.obs, smp.snr_dB)
        tFeat[i] = time.perf_counter() - t0
        tDnn[i] = predict_allocation(model, x)[3]

    if not labelReproduced.all():
        warnings.warn(f"compare_with_baseline: {np.sum(~labelReproduced)} re-simulated labels differ "
                      "from the dataset (check seeds/config).")

    tExh = tChan + tCand.sum(axis=1)
    T = Struct()
    T.exhaustive_ms = 1e3 * tExh.mean()
    T.exhaustiveMedian_ms = 1e3 * np.median(tExh)
    T.channelBuild_ms = 1e3 * tChan.mean()
    T.perCandidate_ms = 1e3 * tCand.mean(axis=0)
    T.dnnFeatures_ms = 1e3 * tFeat.mean()
    T.dnnInference_ms = 1e3 * tDnn.mean()
    T.dnnTotal_ms = T.dnnFeatures_ms + T.dnnInference_ms
    T.dnnBatchPerSample_ms = 1e3 * results.dnnBatchTime_s / results.numTest
    T.speedup = T.exhaustive_ms / T.dnnTotal_ms
    T.numSamples = nTime
    T.labelsReproduced_pct = 100 * labelReproduced.mean()

    # ---------------- accuracy / time trade-off -------------------------------
    optScore = results.optimal.score.mean()
    steps = [s for s in (cfg.alloc.step * np.array([1, 2, 4, 8])) if cfg.sys.N_total % s == 0]
    idxT = data.idxTest
    tr = []
    for s in steps:
        sub = np.flatnonzero(cand % s == 0)
        k = np.argmax(data.score[np.ix_(idxT, sub)], axis=1)
        sc = data.score[idxT, sub[k]]
        tr.append(dict(name=f"Search, step {s} ({sub.size} cand.)",
                       time_ms=T.channelBuild_ms + T.perCandidate_ms[sub].sum(),
                       pctOfOpt=100 * sc.mean() / optScore))
    tr.append(dict(name="DNN", time_ms=T.dnnTotal_ms, pctOfOpt=100 * results.dnn.score.mean() / optScore))
    tr.append(dict(name=f"Best fixed (N_OFDM={results.bestFixedNofdm})", time_ms=np.nan,
                   pctOfOpt=100 * results.bestFixed.score.mean() / optScore))
    T.tradeoff = tr

    print("\n=================== COMPUTATION TIME (per decision) ===================")
    print(f"  Exhaustive search ({A} candidates): {T.exhaustive_ms:8.2f} ms  (median {T.exhaustiveMedian_ms:.2f} ms)")
    print(f"      of which TF channel build    : {T.channelBuild_ms:8.2f} ms")
    print(f"  DNN total                        : {T.dnnTotal_ms:8.3f} ms")
    print(f"      feature extraction           : {T.dnnFeatures_ms:8.3f} ms")
    print(f"      inference (single sample)    : {T.dnnInference_ms:8.3f} ms")
    print(f"      inference (batched, /sample) : {T.dnnBatchPerSample_ms:8.4f} ms")
    print(f"  Speed-up (exhaustive / DNN)      : {T.speedup:8.1f} x")
    print(f"  Labels reproduced from seeds     : {T.labelsReproduced_pct:8.1f} %")
    print("  Accuracy / time trade-off:")
    for t in tr:
        print(f"    {t['name']:<34} {t['time_ms']:9.3f} ms   {t['pctOfOpt']:6.2f} % of optimal score")
    print("=========================================================================")
    return T
