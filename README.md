# DNN-based OFDM/OTFS Subcarrier Allocation for ISAC (Python)

Python port of the MATLAB project [`DNN-OTFS-OFDM`](https://github.com/ParasharDeb/DNN-OTFS-OFDM).
It uses the same models, defaults and pipeline, but needs only NumPy, PyTorch and Matplotlib (no MATLAB toolboxes).

An ISAC base station shares **128 subcarriers** between **OFDM** (lower block, communication only) and **OTFS** (upper block, communication + monostatic radar).
A DNN predicts the best split `N_OFDM ∈ {0, 8, …, 128}` from noisy, measurable channel and radar observations.
It is compared against a genie **exhaustive search** over all 17 candidate splits and against fixed splits.
See the MATLAB repo's `description.md` for the full system description. All parameters and defaults are the same.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
                                 # CPU-only torch: pip install torch --index-url https://download.pytorch.org/whl/cpu
python main.py --quick           # smoke test: 1 500 samples
python main.py                   # full run: 12 000 samples
```

Options: `--samples N`, `--workers N` (1 = serial), `--no-validation`, `--regenerate`, `--no-retrain`.
All other settings are in `ofdm_otfs_dnn/config/simulation_config.py`.

## Outputs (`results/`)

| File | Content |
|---|---|
| `data/dataset.npz` (+ `dataset.csv`) | features, labels and the per-candidate metric table. Reused when the config fingerprint matches |
| `models/allocation_dnn.pt` | trained network + normalisation statistics |
| `results.pkl` | per-rule test results, summary metrics, timing |
| `link_validation.pkl` | waveform-level vs analytical BER |
| `console_output.txt` | full console log |
| `plots/*.png` | 14 figures (00 link validation, 01–13 same as MATLAB) |

## MATLAB → Python mapping

| MATLAB | Python |
|---|---|
| `main.m` | `main.py` |
| `config/simulationConfig.m` | `ofdm_otfs_dnn/config/simulation_config.py` |
| `simulation/generateChannel.m`, `generateClutter.m`, `computeTFChannel.m`, `estimateCSI.m`, `evaluateAllocation.m`, `sensingMetric.m`, `qamBER.m`, `simulateChannel.m` | `ofdm_otfs_dnn/simulation/<snake_case>.py` |
| `simulation/generateOFDM.m`, `generateOTFS.m`, `ofdmModulate.m`, `ofdmDemodulate.m` (+ `qammod`/`qamdemod`) | `ofdm_otfs_dnn/simulation/waveforms.py` |
| `optimization/computeScore.m`, `exhaustiveSearch.m` | `ofdm_otfs_dnn/optimization/` |
| `dataset/extractFeatures.m`, `generateDataset.m`, `preprocessDataset.m` | `ofdm_otfs_dnn/dataset/` |
| `dnn/buildDNN.m`, `trainDNN.m`, `predictAllocation.m`, `testDNN.m` | `ofdm_otfs_dnn/dnn/` (PyTorch) |
| `evaluation/*.m` | `ofdm_otfs_dnn/evaluation/` |
| `utils/*.m` | `ofdm_otfs_dnn/utils/` (`checkToolboxes` → `check_dependencies`, `saveFigure`/`styleAxes` → `plotting`, `diary` → `tee`) |

## Differences from the MATLAB version

- **Random numbers.** Each sample uses its own `numpy.random.default_rng(seed + i)`. Results are reproducible within Python, but they are not bit-identical to MATLAB's `twister` stream. Datasets from the two versions differ in their individual samples. Their statistics should match.
- **Array layout.** `compute_tf_channel` returns `H` with shape `[N, K, K]` (symbol first), so `H[n]` is one symbol's K×K matrix. MATLAB uses `K×K×N`. Indices are 0-based throughout (class labels `0…16`, subcarriers `0…127`). Sample IDs stay `1…numSamples`.
- **3GPP TDL profiles.** These are hard-coded from TR 38.901 Table 7.7.2 (TDL-A/C/D), replacing `nrTDLChannel` from the 5G Toolbox. In TDL-D, the LOS and Rayleigh components of tap 1 are merged into one specular tap.
- **QAM.** BER uses the exact Gray square-QAM expression (Cho & Yoon), which is what `berawgn` computes. `qammod`/`qamdemod` are replaced by an equivalent Gray mapper with unit average power.
- **DNN.** PyTorch replaces `trainnet`/`trainNetwork`. The setup matches MATLAB: Glorot init, Adam, L2 on weights only, step LR schedule, last partial mini-batch dropped, and early stopping that restores the best-validation weights.
- **Parallelism.** A `ProcessPoolExecutor` replaces `parfor`. BLAS is pinned to one thread per process (see `ofdm_otfs_dnn/__init__.py`), because multi-threaded OpenBLAS is about 100× slower on the many small batched solves.
- **Figures** are PNG only (no `.fig`).
