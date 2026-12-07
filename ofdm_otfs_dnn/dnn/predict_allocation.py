import time

import numpy as np
import torch


def predict_allocation(model, Xraw):
    """DNN inference: raw feature vector(s) -> valid OFDM/OTFS split.

    Xraw   : [n x F] (or [F]) UN-normalised features (output of extract_features)
    returns (nOFDM [n], nOTFS [n], scores, elapsed_s)
      nOFDM  : always one of model.candidates
      nOTFS  : N_total - nOFDM (the constraint holds by construction)
      scores : [n x A] softmax probabilities (classification) or [n] raw
               regression output N_OFDM/N_total
    """
    Xraw = np.atleast_2d(np.asarray(Xraw, dtype=float))
    assert Xraw.shape[1] == model.norm.mu.size, \
        f"predict_allocation: expected {model.norm.mu.size} features, got {Xraw.shape[1]}."

    t0 = time.perf_counter()
    X = (Xraw - model.norm.mu) / model.norm.sigma
    with torch.no_grad():
        Y = model.net(torch.as_tensor(X, dtype=torch.float32))
        if model.mode == "classification":
            Y = torch.softmax(Y, dim=1)
    Y = Y.numpy().astype(float)

    if model.mode == "classification":
        scores = Y
        nOFDM = model.candidates[np.argmax(scores, axis=1)]
    else:
        scores = Y.ravel()
        # Map continuous output to the nearest allowed allocation and clip to [0, N_total].
        nOFDM = np.round(scores * model.N_total / model.step) * model.step
        nOFDM = np.clip(nOFDM, 0, model.N_total).astype(int)
    nOTFS = model.N_total - nOFDM
    return nOFDM, nOTFS, scores, time.perf_counter() - t0
