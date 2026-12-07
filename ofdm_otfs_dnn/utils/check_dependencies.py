"""Replacement for checkToolboxes.m: report the Python packages in use."""
import importlib
import platform
import sys


def check_dependencies() -> dict:
    """Required: numpy, torch, matplotlib.  No SciPy / toolbox equivalents are needed:
    3GPP TDL profiles, QAM BER and the radar equation are implemented in closed form."""
    out = {}
    print(f"Python {platform.python_version()} ({sys.platform})")
    missing = []
    for name in ("numpy", "torch", "matplotlib"):
        try:
            mod = importlib.import_module(name)
            out[name] = mod.__version__
            print(f"  {name:<11}: {mod.__version__}")
        except ImportError:
            out[name] = None
            missing.append(name)
            print(f"  {name:<11}: NOT INSTALLED")
    if missing:
        raise ImportError(f"Missing required package(s): {', '.join(missing)}. "
                          "Install with: pip install -r requirements.txt")
    return out
