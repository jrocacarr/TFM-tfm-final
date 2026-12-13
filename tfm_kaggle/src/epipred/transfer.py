"""Safe weight transfer between homologous sequence models."""
from __future__ import annotations

import torch


def adapt_encoder(source_model, target_model, strategy="frozen_encoder"):
    """Transfer compatible weights and freeze the backbone when requested.

    Partial shape-based copying is intentionally not performed: mismatched
    architectures or feature dimensions should be resolved explicitly rather
    than silently transferring a subset of unrelated weights.
    """
    if source_model.__class__ is not target_model.__class__:
        raise TypeError("El model font i el model objectiu han de tenir la mateixa arquitectura.")
    source_state = source_model.state_dict()
    target_state = target_model.state_dict()
    if source_state.keys() != target_state.keys():
        raise ValueError("L'estructura de capes del model font i objectiu no coincideix.")
    mismatched = [
        key for key in source_state
        if source_state[key].shape != target_state[key].shape
    ]
    if mismatched:
        raise ValueError(f"Dimensions incompatibles per transfer learning: {mismatched}")
    target_model.load_state_dict(source_state, strict=True)

    if strategy == "frozen_encoder":
        for name, parameter in target_model.named_parameters():
            parameter.requires_grad = "head" in name
    elif strategy == "full_finetuning":
        for parameter in target_model.parameters():
            parameter.requires_grad = True
    elif strategy == "scratch":
        raise ValueError("Per a scratch cal instanciar un model nou sense carregar pesos font.")
    else:
        raise ValueError("strategy ha de ser frozen_encoder o full_finetuning.")
    return target_model
