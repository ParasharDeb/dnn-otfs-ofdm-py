"""Every tunable parameter of the project, in one place.

Edit values here only.  Derived quantities are computed at the bottom of
``simulation_config()`` and must not be edited.
"""
from __future__ import annotations

import copy
import os
from types import SimpleNamespace

import numpy as np


class Struct(SimpleNamespace):
    """MATLAB-struct-like container with attribute access and deep copy."""

    def copy(self) -> "Struct":
        return copy.deepcopy(self)

    def to_dict(self) -> dict:
        out = {}
        for k, v in vars(self).items():
            if isinstance(v, Struct):
                out[k] = v.to_dict()
            elif isinstance(v, np.ndarray):
                out[k] = v.tolist()
            elif isinstance(v, (np.floating, np.integer)):
                out[k] = v.item()
            elif isinstance(v, tuple):
                out[k] = list(v)
            else:
                out[k] = v
        return out


def simulation_config() -> Struct:
    cfg = Struct()

    # ------------------------------------------------------------- general
    cfg.seed = 2026                        # master seed; sample i uses seed + i

    # ------------------------------------------------------------- numerology
    cfg.sys = Struct(
        N_total=128,                       # total subcarriers shared by OFDM + OTFS
        scs=15e3,                          # subcarrier spacing [Hz] (LTE / NR mu=0)
        Nfft=128,                          # FFT size (= N_total: no guard band, simplification)
        Ncp=16,                            # CP length [samples] -> 8.33 us (12.5 %)
        Nsym=32,                           # OFDM symbols per frame = OTFS Doppler bins
        fc=5.9e9,                          # carrier [Hz] (ITS / V2X band) - for radar Doppler
        qamOrder=16,                       # QAM order for BER (4, 16, 64, 256)
    )

    # ------------------------------------------------------------- allocation
    cfg.alloc = Struct(step=8)             # granularity of N_OFDM (must divide N_total)

    # ------------------------------------------------------------- comm channel
    cfg.chan = Struct(
        profiles=["TDL-A", "TDL-C", "TDL-D"],    # 3GPP TR 38.901 (TDL-D = LOS)
        useStandardProfiles=True,          # use the TR 38.901 tables (else exponential PDP)
        delaySpreadRange=[30e-9, 800e-9],  # RMS delay spread [s], log-uniform
        maxDopplerRange=[0.0, 2000.0],     # max Doppler of moving paths [Hz] (2 kHz @ 5.9 GHz ~ 366 km/h)
        dynamicFractionSet=[0, 0.25, 0.5, 0.75, 1],  # share of paths that move
        snrSet_dB=list(range(0, 31, 5)),   # average SNR per resource element [dB]
    )

    # ------------------------------------------------------------- pilots
    cfg.pilot = Struct(nyquistOversampling=2)    # pilot lattice density vs. 2-D Nyquist rate

    # ------------------------------------------------------------- CSI observations (DNN input)
    cfg.csi = Struct(
        pilotBoost_dB=3,                   # sounding-pilot power boost
        nullSpacing=8,                     # null tones for ICI measurement
        numSubbands=16,                    # sub-band gains in the feature vector
        freqLags=[1, 4, 16],               # frequency-correlation lags [subcarriers]
        timeLags=[1, 4, 16],               # time-correlation lags [symbols]
        radarPowerErr_dB=1,                # std of radar power measurements [dB]
        moverDetectThreshold_dB=13,        # full-band SNR needed to see a mover
    )

    # ------------------------------------------------------------- sensing (monostatic radar)
    cfg.sens = Struct(
        Pt_W=10,                           # total transmit power [W] (40 dBm small cell)
        antennaGain_dBi=15,                # Tx = Rx array gain [dBi]
        noiseFigure_dB=7,
        systemLoss_dB=3,
        T0=290,                            # reference temperature [K]
        Pfa=1e-6,                          # false-alarm probability
        targetRCSRange_dBsm=[-20, 0],      # UAV / pedestrian / cyclist
        targetRangeMin=50,                 # [m]  (max set by the CP, see derived)
        targetSpeedMax=40,                 # max |radial speed| of target [m/s]
        numMoversMax=4,                    # moving clutter objects (vehicles)
        moverRCSRange_dBsm=[0, 10],
        moverSpeedMax=40,                  # [m/s]
        staticCNRRange_dB=[20, 50],        # static clutter-to-noise ratio per RE
        clutterCancellation_dB=40,         # zero-Doppler clutter suppression
    )

    # ------------------------------------------------------------- objective
    # score = alpha*SE/log2(1+SNR) + beta*Pd - gamma*BER_norm   (compute_score.py)
    cfg.obj = Struct(
        alpha=1.0,                         # communication rate
        beta=0.5,                          # sensing (detection probability)
        gamma=0.5,                         # reliability (log-scaled uncoded BER)
        delta=0.0,                         # optional OTFS receiver-complexity penalty (off)
        berFloor=1e-6,                     # BER treated as error-free
    )

    # ------------------------------------------------------------- dataset
    cfg.data = Struct(
        numSamples=12000,                  # channel realisations (= samples)
        split=[0.70, 0.15, 0.15],
        useParallel=True,                  # multiprocessing pool for dataset generation
        numWorkers=None,                   # None -> os.cpu_count()
        saveCSV=True,
    )

    # ------------------------------------------------------------- DNN
    cfg.dnn = Struct(
        mode="classification",             # 'classification' | 'regression'
        hiddenUnits=[128, 64, 32],
        dropout=0.1,
        maxEpochs=150,
        miniBatchSize=256,
        initialLearnRate=1e-3,
        learnRateDropPeriod=40,            # epochs
        learnRateDropFactor=0.5,
        l2Regularization=1e-4,
        validationPatience=20,             # early stopping (validation checks)
        validationFrequencyEpochs=1,
        verboseEveryEpochs=5,
    )

    # ------------------------------------------------------------- evaluation
    cfg.eval = Struct(
        numTimingSamples=200,              # samples re-run to time exhaustive search
        demoSampleIndex=1,                 # test sample printed in the final demo (1-based)
    )

    # ------------------------------------------------------------- link-abstraction validation
    cfg.validation = Struct(
        enable=True,
        snr_dB=list(range(0, 31, 5)),
        dopplers=[100, 2000],
        nOFDM=64,
        numFrames=20,
        integerDelays=True,
    )

    # ------------------------------------------------------------- run control
    cfg.run = Struct(
        regenerateDataset=False,           # False: reuse results/data/dataset.npz if compatible
        retrain=True,
    )

    # ------------------------------------------------------------- constants
    cfg.const = Struct(c=299792458.0, kB=1.380649e-23)

    # ============================================================= derived (do not edit)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    results = os.path.join(root, "results")
    cfg.paths = Struct(
        root=root,
        results=results,
        data=os.path.join(results, "data"),
        plots=os.path.join(results, "plots"),
        models=os.path.join(results, "models"),
    )

    derive(cfg)
    return cfg


def derive(cfg: Struct) -> Struct:
    """(Re)compute derived quantities; call again after editing cfg in code."""
    s = cfg.sys
    s.Ts = 1.0 / (s.Nfft * s.scs)                 # sample period [s]
    s.Tcp = s.Ncp * s.Ts                          # CP duration [s]
    s.Tsym = (s.Nfft + s.Ncp) * s.Ts              # symbol incl. CP [s]
    s.Tframe = s.Nsym * s.Tsym

    cfg.alloc.candidates = np.arange(0, s.N_total + 1, cfg.alloc.step)   # candidate N_OFDM values
    cfg.alloc.numClasses = cfg.alloc.candidates.size
    validate_config(cfg)
    return cfg


def validate_config(cfg: Struct) -> None:
    s = cfg.sys
    assert s.N_total % cfg.alloc.step == 0, "alloc.step must divide N_total."
    assert s.Nfft == s.N_total, "This prototype requires Nfft == N_total."
    assert s.N_total % cfg.csi.numSubbands == 0, "numSubbands must divide N_total."
    assert s.Nsym % 2 == 0 and s.N_total % 4 == 0, "Nsym must be even, N_total a multiple of 4."
    assert all(d < s.N_total for d in cfg.csi.freqLags) and all(d < s.Nsym for d in cfg.csi.timeLags), \
        "Correlation lags too large."
    assert abs(sum(cfg.data.split) - 1) < 1e-9 and all(x > 0 for x in cfg.data.split), \
        "data.split must be positive and sum to 1."
    assert cfg.dnn.mode in ("classification", "regression"), "dnn.mode must be classification or regression."
    assert cfg.sens.targetRangeMin < 0.9 * cfg.const.c * s.Tcp / 2, "targetRangeMin beyond CP-limited range."
    assert s.qamOrder in (4, 16, 64, 256), "qamOrder must be 4, 16, 64 or 256."
