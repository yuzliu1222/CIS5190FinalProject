import torch
from typing import Any, List, Tuple


def prepare_data(path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Implement prepare_data(csv_path) -> (X, y).")


