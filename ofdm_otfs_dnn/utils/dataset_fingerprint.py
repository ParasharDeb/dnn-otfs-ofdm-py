import json


def dataset_fingerprint(cfg) -> str:
    """Text signature of every setting that changes the SIMULATED data.

    The objective weights (cfg.obj) are deliberately excluded: labels are
    recomputed from the stored per-candidate metrics, so changing alpha/beta/
    gamma never requires re-simulation.  The DNN settings are excluded too.
    """
    sys_ = {k: v for k, v in cfg.sys.to_dict().items() if k not in ("Ts", "Tcp", "Tsym", "Tframe")}
    s = {
        "seed": cfg.seed,
        "sys": sys_,
        "alloc": cfg.alloc.step,
        "chan": cfg.chan.to_dict(),
        "pilot": cfg.pilot.to_dict(),
        "csi": cfg.csi.to_dict(),
        "sens": cfg.sens.to_dict(),
        "n": cfg.data.numSamples,
    }
    return json.dumps(s, sort_keys=True)
