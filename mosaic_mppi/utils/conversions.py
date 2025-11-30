import torch
import numpy as np
from typing import Optional

def np_to_tensor(arr, device: str = 'cpu', dtype=torch.float32):
    if arr is None:
        return None
    return torch.as_tensor(arr, dtype=dtype, device=device)

def to_device(module: torch.nn.Module, device: Optional[str] = None):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    module.to(device)
    return module
