"""End-to-end pipeline: AI-based OFDM/OTFS resource allocation for ISAC.

    python main.py                 # full run (12 000 samples)
    python main.py --quick         # smoke test (1 500 samples, short validation)
    python main.py --help

  Stage 0  Dependency check, paths, seed
  Stage 1  Link-abstraction validation (waveform-level Monte Carlo)   [optional]
  Stage 2  Dataset: channel -> CSI -> exhaustive search -> labels    [cached]
  Stage 3  Pre-processing: labels for current weights, split, normalisation
  Stage 4  DNN training (or reuse of the saved model)
  Stage 5  Testing on held-out channels: DNN vs exhaustive search vs fixed splits
  Stage 6  Computation-time comparison and accuracy/time trade-off
  Stage 7  Figures
  Stage 8  Save model + results, print the final demonstration

All parameters: ofdm_otfs_dnn/config/simulation_config.py.
"""
import argparse
import os
import pickle
import time

import ofdm_otfs_dnn  # noqa: F401  (must come before numpy: pins BLAS threads)
import numpy as np

from ofdm_otfs_dnn.config import simulation_config
from ofdm_otfs_dnn.config.simulation_config import derive
from ofdm_otfs_dnn.dataset.extract_features import extract_features
from ofdm_otfs_dnn.dataset.generate_dataset import generate_dataset, load_dataset
from ofdm_otfs_dnn.dataset.preprocess_dataset import preprocess_dataset
from ofdm_otfs_dnn.dnn.predict_allocation import predict_allocation
from ofdm_otfs_dnn.dnn.test_dnn import test_dnn
from ofdm_otfs_dnn.dnn.train_dnn import load_model, save_model, train_dnn
from ofdm_otfs_dnn.evaluation.calculate_metrics import calculate_metrics
from ofdm_otfs_dnn.evaluation.compare_with_baseline import compare_with_baseline
from ofdm_otfs_dnn.evaluation.plot_results import plot_results
from ofdm_otfs_dnn.evaluation.validate_link_abstraction import validate_link_abstraction
from ofdm_otfs_dnn.optimization.exhaustive_search import exhaustive_search
from ofdm_otfs_dnn.utils.check_dependencies import check_dependencies
from ofdm_otfs_dnn.utils.dataset_fingerprint import dataset_fingerprint
from ofdm_otfs_dnn.utils.regenerate_sample import regenerate_sample
from ofdm_otfs_dnn.utils.tee import Tee


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="smoke test: 1500 samples, 3 validation frames")
    p.add_argument("--samples", type=int, help="override cfg.data.numSamples")
    p.add_argument("--workers", type=int, help="worker processes for dataset generation (1 = serial)")
    p.add_argument("--no-validation", action="store_true", help="skip Stage 1")
    p.add_argument("--regenerate", action="store_true", help="force dataset regeneration")
    p.add_argument("--no-retrain", action="store_true", help="reuse results/models/allocation_dnn.pt if present")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = simulation_config()
    if args.quick:
        cfg.data.numSamples = 1500
        cfg.validation.numFrames = 3
        cfg.eval.numTimingSamples = 50
    if args.samples:
        cfg.data.numSamples = args.samples
    if args.workers:
        cfg.data.numWorkers = args.workers
        cfg.data.useParallel = args.workers > 1
    if args.no_validation:
        cfg.validation.enable = False
    if args.regenerate:
        cfg.run.regenerateDataset = True
    if args.no_retrain:
        cfg.run.retrain = False
    derive(cfg)

    # ---------------------------------------------------------------- Stage 0
    for d in (cfg.paths.data, cfg.paths.plots, cfg.paths.models, cfg.paths.results):
        os.makedirs(d, exist_ok=True)
    with Tee(os.path.join(cfg.paths.results, "console_output.txt")):
        run(cfg)


def run(cfg):
    check_dependencies()
    print(f"\nTotal subcarriers: {cfg.sys.N_total} | candidates N_OFDM = {cfg.alloc.candidates.tolist()} | "
          f"{cfg.sys.qamOrder}-QAM | weights a={cfg.obj.alpha:.2f} b={cfg.obj.beta:.2f} "
          f"g={cfg.obj.gamma:.2f} d={cfg.obj.delta:.2f}\n")

    # ---------------------------------------------------------------- Stage 1
    if cfg.validation.enable:
        print("=== Stage 1: link-abstraction validation ===")
        val = validate_link_abstraction(cfg)
        with open(os.path.join(cfg.paths.results, "link_validation.pkl"), "wb") as fh:
            pickle.dump(val, fh)

    # ---------------------------------------------------------------- Stage 2
    print("\n=== Stage 2: dataset ===")
    dsFile = os.path.join(cfg.paths.data, "dataset.npz")
    ds = None
    if not cfg.run.regenerateDataset and os.path.exists(dsFile):
        cached = load_dataset(dsFile)
        if cached.fingerprint == dataset_fingerprint(cfg):
            ds = cached
            print(f"Reusing {dsFile} ({ds.X.shape[0]} samples, created {ds.created}).")
        else:
            print("Existing dataset was generated with different settings: regenerating.")
    if ds is None:
        ds = generate_dataset(cfg)

    # ---------------------------------------------------------------- Stage 3
    print("\n=== Stage 3: pre-processing ===")
    data = preprocess_dataset(ds, cfg)

    # ---------------------------------------------------------------- Stage 4
    print("\n=== Stage 4: DNN training ===")
    modelFile = os.path.join(cfg.paths.models, "allocation_dnn.pt")
    if cfg.run.retrain or not os.path.exists(modelFile):
        model = train_dnn(cfg, data)
        save_model(model, modelFile, extra=dict(objUsed=cfg.obj.to_dict(), datasetFingerprint=ds.fingerprint))
        print(f"Saved trained model to {modelFile}")
    else:
        model = load_model(modelFile)
        print(f"Loaded trained model from {modelFile}")

    # ---------------------------------------------------------------- Stage 5
    print("\n=== Stage 5: testing ===")
    results = test_dnn(cfg, model, ds, data)
    summary = calculate_metrics(results, cfg)

    # ---------------------------------------------------------------- Stage 6
    print("\n=== Stage 6: computation time ===")
    timing = compare_with_baseline(cfg, model, ds, data, results)

    # ---------------------------------------------------------------- Stage 7
    print("\n=== Stage 7: figures ===")
    plot_results(cfg, ds, data, model, results, summary, timing)

    # ---------------------------------------------------------------- Stage 8
    with open(os.path.join(cfg.paths.results, "results.pkl"), "wb") as fh:
        pickle.dump(dict(results=results, summary=summary, timing=timing, cfg=cfg.to_dict()), fh)

    # Final demonstration on one held-out test channel (re-simulated from its seed).
    k = min(cfg.eval.demoSampleIndex, data.idxTest.size) - 1
    row = data.idxTest[k]
    sid = int(ds.meta.sampleId[row])
    smp = regenerate_sample(cfg, sid)
    tE = time.perf_counter()
    ex = exhaustive_search(cfg, smp.ch, smp.scene, smp.snr_dB)
    tE = time.perf_counter() - tE
    tD = time.perf_counter()
    x, _ = extract_features(cfg, smp.obs, smp.snr_dB)
    nO, nT, _, _ = predict_allocation(model, x)
    tD = time.perf_counter() - tD
    nO, nT = int(nO[0]), int(nT[0])
    dnnIdx = int(np.flatnonzero(cfg.alloc.candidates == nO)[0])
    b = ex.bestIdx

    print("\n======================== FINAL DEMONSTRATION ========================")
    print(f"Test channel #{sid}: SNR {smp.snr_dB:.0f} dB, f_D {smp.ch.fDmax:.0f} Hz "
          f"({100 * smp.ch.dynFraction:.0f}% moving paths), DS {1e9 * smp.ch.delaySpread:.0f} ns, {smp.ch.profile}")
    print(f"Total subcarriers: {cfg.sys.N_total}\n")
    print(f"Ground truth allocation (exhaustive search):\n  OFDM = {ex.bestNofdm}\n  OTFS = {ex.bestNotfs}\n")
    print(f"DNN prediction:\n  OFDM = {nO}\n  OTFS = {nT}\n")
    print(f"Allocation error: {nO - ex.bestNofdm} subcarriers\n")
    print("Performance           optimal      DNN")
    print(f"  score             {ex.score[b]:8.4f}  {ex.score[dnnIdx]:8.4f}")
    print(f"  SE (bit/s/Hz)     {ex.SE[b]:8.3f}  {ex.SE[dnnIdx]:8.3f}")
    print(f"  BER               {ex.BER[b]:8.2e}  {ex.BER[dnnIdx]:8.2e}")
    print(f"  Pd (sensing)      {ex.Pd[b]:8.3f}  {ex.Pd[dnnIdx]:8.3f}\n")
    print(f"Inference time:\n  Exhaustive search = {1e3 * tE:.2f} ms\n"
          f"  DNN               = {1e3 * tD:.3f} ms  (features + inference)")
    print(f"\nTest-set summary: exact match {summary.exactMatch_pct:.1f} %, within +-{cfg.alloc.step}: "
          f"{summary.within1_pct:.1f} %, DNN reaches {summary.rules.dnn.scorePctOfOpt:.2f} % of the optimal score")
    print(f"(best fixed split reaches {summary.rules.bestFixed.scorePctOfOpt:.2f} %), "
          f"mean speed-up {timing.speedup:.0f}x.")
    print("=====================================================================")
    print(f"\nAll outputs saved in: {cfg.paths.results}")


if __name__ == "__main__":
    main()
