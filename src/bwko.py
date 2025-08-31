import argparse
from typing import Dict, Tuple
import numpy as np
from .utils import load_config, seed_everything
from .fit_eval import fitness_from_config

def sample_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(rng.uniform(low, high))




def sample_choice(rng: np.random.Generator, choices: list) -> float:
    idx = int(rng.integers(0, len(choices)))
    return choices[idx]

def decode_candidate(base_cfg: Dict, x: Dict) -> Dict:
    cfg = dict(base_cfg)
    cfg = {**cfg}
    # Apply decoded hyperparameters
    cfg["train"]["lr"] = 10 ** x["log10_lr"]
    cfg["model"]["dropout"] = x["dropout"]
    cfg["model"]["hidden_size"] = int(x["hidden_size"])
    cfg["train"]["batch_size"] = int(x["batch_size"])
    # Multi task loss weights available if you add them to loss
    cfg.setdefault("loss", {})
    cfg["loss"]["lambda_s"] = x["lambda_s"]
    cfg["loss"]["lambda_c"] = 1.0 - x["lambda_s"]
    cfg["quantum"]["n_qubits"] = int(x["n_qubits"])
    cfg["quantum"]["depth"] = int(x["depth"])
    return cfg

def cauchy_mutation(rng: np.random.Generator, y: float, alpha: float = 1.0, beta: float = 0.0) -> float:
    # Eq. (30) distribution. Use numpy standard Cauchy which has location=0, scale=1
    return float(y + alpha * rng.standard_cauchy() + beta)


def run_bwko(base_cfg: Dict) -> Tuple[Dict, float]:
    rng = np.random.default_rng(base_cfg.get("seed", 1337))
    space = base_cfg["bwko"]["search_space"]
    pop = base_cfg["bwko"]["population"]
    iters = base_cfg["bwko"]["iterations"]

    def init_candidate() -> Dict:
        return {
            "log10_lr": sample_uniform(rng, *space["log10_lr"]),
            "dropout": sample_uniform(rng, *space["dropout"]),
            "hidden_size": sample_choice(rng, space["hidden_size"]),
            "batch_size": sample_choice(rng, space["batch_size"]),
            "lambda_s": sample_uniform(rng, *space["lambda_s"]),
            "n_qubits": sample_choice(rng, space["n_qubits"]),
            "depth": sample_choice(rng, space["depth"]),
        }


    P = [init_candidate() for _ in range(pop)]
    fitness = []
    for cand in P:
        cfg = decode_candidate(base_cfg, cand)
        f = fitness_from_config(cfg)
        fitness.append(f)
    leader_idx = int(np.argmax(fitness))

    def fight_step(val: float, T: int, N: int) -> float:
        # Eqs. (26) and (27)
        ra = rng.uniform(0.0, 1.0)
        q = 0.9
        m = 0.05 * np.exp(-2 * (T / N) ** 2)
        if rng.uniform(0.0, 1.0) < q:
            return val + m * (1.0 + np.sin(ra)) * val
        else:
            return val + m * (2 * ra - 1) * val


    def migrate_step(val: float, leader_val: float) -> float:
        # Eqs. (28) and (29)
        ra = rng.uniform(0.0, 1.0)
        s = 2.0 * np.sin(ra + np.pi / 2.0)
        noise = rng.standard_cauchy()
        return val + noise * (leader_val - s * val)
    for T in range(1, iters + 1):
        newP = []
        newfit = []
        leader = P[leader_idx]
        for i, cand in enumerate(P):
            # Apply fight and migrate on each real valued dimension
            cand2 = dict(cand)
            cand2["log10_lr"] = fight_step(cand2["log10_lr"], T, iters)
            cand2["dropout"] = np.clip(fight_step(cand2["dropout"], T, iters), 0.0, 0.9)
            cand2["lambda_s"] = np.clip(fight_step(cand2["lambda_s"], T, iters), 0.0, 1.0)
            # Migrate toward leader for some dims
            cand2["log10_lr"] = migrate_step(cand2["log10_lr"], leader["log10_lr"])
            cand2["dropout"] = np.clip(migrate_step(cand2["dropout"], leader["dropout"]), 0.0, 0.9)
            cand2["lambda_s"] = np.clip(migrate_step(cand2["lambda_s"], leader["lambda_s"]), 0.0, 1.0)
            # Discrete dims: random jump toward leader occasionally
            if rng.uniform() < 0.5:
                cand2["hidden_size"] = leader["hidden_size"]
            if rng.uniform() < 0.5:
                cand2["batch_size"] = leader["batch_size"]
            if rng.uniform() < 0.5:
                cand2["n_qubits"] = leader["n_qubits"]
            if rng.uniform() < 0.5:
                cand2["depth"] = leader["depth"]


            cfg = decode_candidate(base_cfg, cand2)
            f = fitness_from_config(cfg)
            # Greedy replace
            if f > fitness[i]:
                newP.append(cand2)
                newfit.append(f)
            else:
                newP.append(cand)
                newfit.append(fitness[i])

        P, fitness = newP, newfit
        leader_idx = int(np.argmax(fitness))
        print(f"iter={T} best_fit={fitness[leader_idx]:.4f}")


    best = P[leader_idx]
    best_cfg = decode_candidate(base_cfg, best)
    return best_cfg, float(fitness[leader_idx])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 1337))
    best_cfg, best_fit = run_bwko(cfg)
    print("Best config:", best_cfg)
    print({"best_fitness": best_fit})


if __name__ == "__main__":
    main()