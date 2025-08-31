from typing import Dict
import copy
from .train import train_once




def fitness_from_config(base_cfg: Dict) -> float:
# Train a short run and return validation score. BWKO will maximize this.
    cfg = copy.deepcopy(base_cfg)
    # Reduce epochs inside search for speed
    cfg["train"]["epochs"] = min(cfg["train"].get("epochs", 10), 10)
    return train_once(cfg)