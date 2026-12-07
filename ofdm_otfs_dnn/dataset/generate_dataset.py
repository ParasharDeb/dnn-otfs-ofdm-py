import datetime as _dt
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..config import Struct
from ..optimization.exhaustive_search import exhaustive_search, METRIC_FIELDS
from ..simulation.compute_tf_channel import compute_tf_channel
from ..simulation.estimate_csi import estimate_csi
from ..simulation.generate_channel import generate_channel
from ..simulation.generate_clutter import generate_clutter
from ..utils.dataset_fingerprint import dataset_fingerprint
from ..utils.regenerate_sample import sample_rng
from .extract_features import extract_features

STORED_METRICS = METRIC_FIELDS + ("score",)


def generate_dataset(cfg) -> Struct:
    """Simulate channels, observations and exhaustive-search labels.

    For every sample i (one independent channel realisation, own seed cfg.seed + i):
      1. generate_channel   -> comm channel (delays, Dopplers, gains)
      2. generate_clutter   -> sensing scene
      3. SNR drawn from cfg.chan.snrSet_dB
      4. compute_tf_channel -> exact TF channel incl. ICI       (TRUE CSI)
      5. estimate_csi       -> noisy observations               (DNN INPUT side)
      6. extract_features   -> feature vector x_i
      7. exhaustive_search  -> metrics of EVERY candidate split + best split

    The full per-candidate metric table is stored, so the DNN's chosen split can
    be scored exactly and labels can be recomputed for other objective weights.
    Saved to cfg.paths.data/dataset.npz (+ dataset.csv if cfg.data.saveCSV).
    """
    nS = cfg.data.numSamples
    A = cfg.alloc.numClasses
    os.makedirs(cfg.paths.data, exist_ok=True)

    workers = cfg.data.numWorkers or os.cpu_count() or 1
    useParallel = cfg.data.useParallel and workers > 1 and nS > 50
    print(f"Generating {nS} samples x {A} candidate splits "
          f"({f'{workers} worker processes' if useParallel else 'serial loop'})...")
    t0 = time.perf_counter()
    every = max(1, round(nS / 20))
    out = []

    def progress(count):
        if count % every == 0 or count == nS:
            el = time.perf_counter() - t0
            print(f"  {count:6d} / {nS} samples  ({el:.0f} s elapsed, ~{el / count * (nS - count):.0f} s left)",
                  flush=True)

    if useParallel:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, s in enumerate(ex.map(simulate_one_sample, [cfg] * nS, range(1, nS + 1), chunksize=16), 1):
                out.append(s)
                progress(i)
    else:
        for i in range(1, nS + 1):
            out.append(simulate_one_sample(cfg, i))
            progress(i)
    print(f"Dataset generated in {(time.perf_counter() - t0) / 60:.1f} min.")

    # ------------------------------------------------------------ assemble arrays
    ds = Struct()
    ds.featureNames = out[0]["featureNames"]
    ds.candidates = cfg.alloc.candidates.copy()
    ds.N_total = cfg.sys.N_total
    ds.X = np.vstack([s["x"] for s in out])                                           # nS x F
    ds.metrics = Struct(**{f: np.vstack([s["metrics"][f] for s in out]) for f in STORED_METRICS})  # nS x A
    ds.meta = Struct(**{f: np.array([s["meta"][f] for s in out]) for f in out[0]["meta"]})
    ds.labelIdx = ds.meta.bestIdx.astype(int)                                         # 0-based
    ds.Y_nOFDM = ds.candidates[ds.labelIdx]
    ds.Y_nOTFS = ds.N_total - ds.Y_nOFDM
    ds.objUsed = cfg.obj.to_dict()
    ds.fingerprint = dataset_fingerprint(cfg)
    ds.created = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ------------------------------------------------------------ validation
    assert np.all(np.isfinite(ds.X)), "Dataset contains non-finite features."
    assert np.all(ds.Y_nOFDM + ds.Y_nOTFS == cfg.sys.N_total), "N_OFDM + N_OTFS != N_total."
    assert ds.metrics.SE.shape == (nS, A), "Metric table has the wrong size."

    save_dataset(ds, os.path.join(cfg.paths.data, "dataset.npz"))
    if cfg.data.saveCSV:
        _save_csv(ds, os.path.join(cfg.paths.data, "dataset.csv"))
    print(f"Saved dataset to {cfg.paths.data}")
    return ds


def simulate_one_sample(cfg, i: int) -> dict:
    rng = sample_rng(cfg, i)                       # per-sample seed: process-safe
    ch = generate_channel(cfg, rng)
    scene = generate_clutter(cfg, rng)
    snr_set = cfg.chan.snrSet_dB
    snr = float(snr_set[rng.integers(len(snr_set))])
    nv = 10 ** (-snr / 10)

    tH = time.perf_counter()
    H = compute_tf_channel(cfg, ch)
    tH = time.perf_counter() - tH

    obs = estimate_csi(cfg, H, nv, scene, rng)
    x, names = extract_features(cfg, obs, snr)
    res = exhaustive_search(cfg, ch, scene, snr, H)

    meta = dict(
        sampleId=i, snr_dB=snr, bestIdx=res.bestIdx, searchTime_s=res.elapsed_s + tH,
        profileIdx=cfg.chan.profiles.index(ch.profile), delaySpread=ch.delaySpread, fDmax=ch.fDmax,
        dynFraction=ch.dynFraction, isLOS=float(ch.isLOS), KfactorDB=ch.KfactorDB, tauMax=ch.tauMax,
        nuMax=ch.nuMax, tgtSNR_dB=10 * np.log10(scene.target.snr), tgtRange=scene.target.range,
        tgtVelocity=scene.target.velocity, tgtRCS_dBsm=scene.target.rcs_dBsm,
        numMovers=scene.movers.snr.size, staticCNR_dB=scene.staticCNR_dB,
    )
    return dict(x=x, featureNames=names, metrics={f: getattr(res, f) for f in STORED_METRICS}, meta=meta)


# ---------------------------------------------------------------- persistence
def save_dataset(ds: Struct, path: str) -> None:
    arrays = {"X": ds.X, "candidates": ds.candidates, "labelIdx": ds.labelIdx,
              "Y_nOFDM": ds.Y_nOFDM, "Y_nOTFS": ds.Y_nOTFS}
    arrays.update({f"metrics__{k}": v for k, v in vars(ds.metrics).items()})
    arrays.update({f"meta__{k}": v for k, v in vars(ds.meta).items()})
    info = dict(featureNames=ds.featureNames, N_total=ds.N_total, objUsed=ds.objUsed,
                fingerprint=ds.fingerprint, created=ds.created)
    np.savez_compressed(path, info=np.array(json.dumps(info)), **arrays)


def load_dataset(path: str) -> Struct:
    with np.load(path, allow_pickle=False) as z:
        info = json.loads(str(z["info"]))
        ds = Struct(**info)
        ds.metrics, ds.meta = Struct(), Struct()
        for k in z.files:
            if k == "info":
                continue
            if k.startswith("metrics__"):
                setattr(ds.metrics, k[9:], z[k])
            elif k.startswith("meta__"):
                setattr(ds.meta, k[6:], z[k])
            else:
                setattr(ds, k, z[k])
    return ds


def _save_csv(ds: Struct, path: str) -> None:
    extra = {"SNR_dB": ds.meta.snr_dB, "fDmax_Hz": ds.meta.fDmax, "delaySpread_ns": ds.meta.delaySpread * 1e9,
             "dynFraction": ds.meta.dynFraction, "isLOS": ds.meta.isLOS,
             "Y_nOFDM": ds.Y_nOFDM, "Y_nOTFS": ds.Y_nOTFS}
    table = np.column_stack([ds.X] + list(extra.values()))
    header = ",".join(list(ds.featureNames) + list(extra.keys()))
    np.savetxt(path, table, delimiter=",", header=header, comments="", fmt="%.10g")
