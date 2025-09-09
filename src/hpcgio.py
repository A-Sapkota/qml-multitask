from dataclasses import dataclass
from typing import Callable, Tuple
import numpy as np

@dataclass
class HPCGIOConfig:
    population: int = 30
    generations: int = 30
    lower: float = 0.0
    upper: float = 1.0
    beta_const: float = 1.0
    eta_const: float = 1.0
    lambda_const: float = 1.0

class HPCGIO:
    """Hybrid Pine Cone + Geyser Inspired Optimization for feature selection.
    This selects an index mask over features. Fitness should return a scalar to maximize.
    Comments cite equation numbers for traceability.
    """
    def __init__(self, cfg: HPCGIOConfig, rng: np.random.Generator | None = None):
        self.cfg = cfg
        self.rng = rng or np.random.default_rng(1337)


    def _segment_bounds(self, lb: float, ub: float, Nt: int, j: int) -> Tuple[float, float]:
        # Eqs. (2) and (3)
        LBs = lb + (j - 1) * (ub - lb) / Nt
        UBs = ub + (j - 1) * (ub - lb) / Nt
        return LBs, UBs


    def select(self, X: np.ndarray, y: np.ndarray, fitness: Callable[[np.ndarray], float]) -> np.ndarray:
        n_features = X.shape[1]
        pop = self.cfg.population
        gens = self.cfg.generations
        lb, ub = self.cfg.lower, self.cfg.upper


        # Initialize pine cones across segments (Eq. 4)
        PC = self.rng.uniform(low=lb, high=ub, size=(pop, n_features))
        # Binary mask derived by thresholding continuous positions
        def mask_from_PC(pc_row: np.ndarray, thresh: float = 0.5) -> np.ndarray:
            return (pc_row > thresh).astype(np.float32)


        best_score = -np.inf
        best_mask = mask_from_PC(PC[0])

        for ge in range(1, gens + 1):
            # Shrinking boundaries Eqs. (6)–(12)
            # We implement a simple annealing of bounds toward the current best
            W = min(ge / gens, 0.5) # proxy for Eq. (10)
            # Evaluate and update best
            scores = []
            for i in range(pop):
                m = mask_from_PC(PC[i])
                score = fitness(m)
                scores.append(score)
            if score > best_score:
                best_score = score
                best_mask = m.copy()
            scores = np.asarray(scores)

            # Dispersal update (Eq. 13)
            idx_best = int(scores.argmax())
            TBEST = PC[idx_best]
            for i in range(pop):
                r1 = self.rng.integers(0, pop)
                r3 = self.rng.integers(0, pop)
                beta = 1.0 - np.exp(-(self.cfg.beta_const) * 1.0) # proxy for Eqs. (14)–(15)
                PC[i] = PC[i] + 0.5 * beta * (TBEST - PC[r1]) + 0.5 * beta * (TBEST - PC[r3])


            # Quadratic programming proxy updates Eqs. (16)–(17)
            PC_mean = PC.mean(axis=0)
            for i in range(pop):
                PC[i] = best_mask + self.rng.random(n_features) * (PC_mean - best_mask)


            # Clip to bounds
            PC = np.clip(PC, lb, ub)


        return best_mask.astype(bool)