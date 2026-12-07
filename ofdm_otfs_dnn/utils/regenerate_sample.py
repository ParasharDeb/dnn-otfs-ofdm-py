import numpy as np

from ..config import Struct
from ..simulation.generate_channel import generate_channel
from ..simulation.generate_clutter import generate_clutter
from ..simulation.compute_tf_channel import compute_tf_channel
from ..simulation.estimate_csi import estimate_csi
from ..dataset.extract_features import extract_features


def sample_rng(cfg, sample_id: int) -> np.random.Generator:
    """Per-sample generator: identical sequence in generate_dataset and here."""
    return np.random.default_rng(cfg.seed + int(sample_id))


def regenerate_sample(cfg, sample_id: int) -> Struct:
    """Re-create dataset sample ``sample_id`` bit-exactly from its seed.

    Uses exactly the same random-number sequence as generate_dataset, so the
    channel, the sensing scene, the SNR and the observations are identical to
    those stored in the dataset.  Used for timing the exhaustive search, the
    final demo, and the CSI plots.

    Output fields: ch, scene, snr_dB, noiseVar, H, obs, x (features)
    """
    rng = sample_rng(cfg, sample_id)
    smp = Struct()
    smp.ch = generate_channel(cfg, rng)
    smp.scene = generate_clutter(cfg, rng)
    snr_set = cfg.chan.snrSet_dB
    smp.snr_dB = float(snr_set[rng.integers(len(snr_set))])
    smp.noiseVar = 10 ** (-smp.snr_dB / 10)
    smp.H = compute_tf_channel(cfg, smp.ch)
    smp.obs = estimate_csi(cfg, smp.H, smp.noiseVar, smp.scene, rng)
    smp.x, _ = extract_features(cfg, smp.obs, smp.snr_dB)
    return smp
