"""DNN-based OFDM/OTFS subcarrier allocation for ISAC (Python port of the MATLAB project)."""
import os as _os

# The simulator solves many small (<=128x128) batched linear systems.  A
# multi-threaded OpenBLAS is ~100x SLOWER on these than a single thread
# (thread start-up dominates), and dataset generation already parallelises
# over processes.  Must be set before numpy is first imported.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")
