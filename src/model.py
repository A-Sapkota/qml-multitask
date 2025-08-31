# src/model.py
from typing import Dict
import torch
import torch.nn as nn
from .qlstm_vqc import QLSTMClassifier


class HQMLBOModel(nn.Module):
    def __init__(self, input_dim: int, hidden_size: int, dropout: float, quantum_cfg: Dict, tasks: Dict):
        super().__init__()
        self.net = QLSTMClassifier(
            input_dim=input_dim,
            hidden_size=hidden_size,
            dropout=dropout,
            n_qubits=quantum_cfg.get("n_qubits", 4),
            depth=quantum_cfg.get("depth", 2),
            tasks=tasks,
        )
        self.net.use_quantum = quantum_cfg.get("enabled", True)

    def forward(self, F_seq: torch.Tensor):
        # F_seq: [B, T, input_dim]
        return self.net(F_seq)
