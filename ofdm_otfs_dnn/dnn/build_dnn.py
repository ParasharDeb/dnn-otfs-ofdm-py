import torch
from torch import nn


def build_dnn(hidden_units, dropout: float, mode: str, num_features: int, num_classes: int) -> nn.Sequential:
    """Fully connected DNN: features -> optimal OFDM/OTFS split.

        input(F) -> [Linear(h) -> ReLU -> Dropout] x len(hidden_units) -> head
    Heads
      classification : Linear(num_classes) -> logits (softmax applied at inference;
                       CrossEntropyLoss includes the softmax during training)
      regression     : Linear(1) predicting N_OFDM / N_total

    Why classification is the default:
      * The label set is small and discrete (17 values); every prediction is a
        valid allocation by construction.
      * The optimal split is often bimodal for a given feature vector; an MSE
        regressor would predict the mean of the two modes.
      * Softmax scores give a confidence measure (fallback to exhaustive search).
    Drawback: cross-entropy ignores ordinal distance, so the performance regret
    is always reported, not only exact-match accuracy.

    Initialisation matches MATLAB's fullyConnectedLayer: Glorot-uniform weights, zero biases.
    """
    layers = []
    prev = num_features
    for h in hidden_units:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = h
    if mode == "classification":
        layers.append(nn.Linear(prev, num_classes))
    elif mode == "regression":
        layers.append(nn.Linear(prev, 1))
    else:
        raise ValueError(f'build_dnn: unknown mode "{mode}".')

    net = nn.Sequential(*layers)
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    return net.to(torch.float32)
