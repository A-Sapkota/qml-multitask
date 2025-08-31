import os
import random
import yaml
import numpy as np
import torch
from dataclasses import dataclass




def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False




def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)




def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)




@dataclass
class RunResult:
    val_metric: float
    config: dict
    artifacts_dir: str