import os
from typing import IO, BinaryIO

import numpy as np
from numpy import typing as npt
import torch

def get_batch(dataset: npt.NDArray, batch_size: int, context_length: int, device = None) -> tuple[torch.Tensor, torch.Tensor]:
    assert len(dataset) > context_length + 1
    indices = np.random.choice(
        len(dataset) - context_length, size=batch_size, replace=True,
    )
    # [0, 1, ..., context_length]
    offsets = np.arange(context_length + 1).reshape(1, -1)
    idx = indices.reshape(batch_size, 1) + offsets

    window = dataset[idx]
    x = window[:,:-1]
    y = window[:,1:]

    x = torch.tensor(x, dtype=torch.long, device=device)
    y = torch.tensor(y, dtype=torch.long, device=device)
    return (x, y)

def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, iter: int, out: str | os.PathLike | BinaryIO | IO[bytes]):
    state_dict = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iter": iter
    }
    torch.save(state_dict, out)

def load_checkpoint(src: str | os.PathLike | BinaryIO | IO[bytes], model: torch.nn.Module, optimizer: torch.optim.Optimizer | None = None) -> int:
    state_dict = torch.load(src)
    model.load_state_dict(state_dict["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state_dict["optimizer"])
    return state_dict["iter"]