# src/qlstm_vqc.py
from typing import Optional
import torch
import torch.nn as nn
import pennylane as qml


class VQCLayer(nn.Module):
    """Simple VQC layer: angle encoding + trainable entangling layers + expectation of PauliZ.
    Keep it lightweight for simulators.
    """
    def __init__(self, n_qubits: int = 4, depth: int = 2, backend: str = "default.qubit", shots: Optional[int] = None):
        super().__init__()
        self.n_qubits = n_qubits
        self.depth = depth
        self.dev = qml.device(backend, wires=n_qubits, shots=shots)
        weight_shapes = {"weights": (depth, n_qubits, 2)}

        @qml.qnode(self.dev, interface="torch")
        def circuit(inputs, weights):
            # Angle encoding of inputs (project to n_qubits beforehand)
            for i in range(n_qubits):
                qml.RX(inputs[i], wires=i)
            for d in range(depth):
                for i in range(n_qubits):
                    qml.RY(weights[d, i, 0], wires=i)
                    qml.RZ(weights[d, i, 1], wires=i)
                # CZ ring
                for i in range(n_qubits - 1):
                    qml.CZ(wires=[i, i + 1])
                qml.CZ(wires=[n_qubits - 1, 0])
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)
        self.proj = nn.Linear(n_qubits, n_qubits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, Dproj] where Dproj == n_qubits
        # Manually run the QNode per sample to avoid TorchLayer's auto-batch reshape
        if x.dim() != 2 or x.size(1) != self.n_qubits:
            raise ValueError(f"Expected [B, {self.n_qubits}] got {tuple(x.shape)}")

        outs = []
        for i in range(x.size(0)):
            outs.append(self.qlayer(x[i]))   # returns [n_qubits]
        z = torch.stack(outs, dim=0)         # [B, n_qubits]
        return self.proj(z)


class QLSTMClassifier(nn.Module):
    """qLSTM-style classifier: F = avg + wavg + b1, then LSTM, then VQC projection, then heads.
    This is a faithful but minimal interpretation of Sec. 3.4.
    """
    def __init__(self, input_dim: int, hidden_size: int, dropout: float, n_qubits: int, depth: int, tasks: dict):
        super().__init__()
        self.use_quantum = True
        self.input_proj = nn.Linear(input_dim, n_qubits)  # project F to qubits
        self.vqc = VQCLayer(n_qubits=n_qubits, depth=depth)
        self.lstm = nn.LSTM(input_size=n_qubits, hidden_size=hidden_size, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head_sent = nn.Linear(hidden_size, tasks.get("sentiment_classes", 6))
        self.head_cyber = nn.Linear(hidden_size, tasks.get("cyber_classes", 2))

    def forward(self, F_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # F_seq: [B, T, Din] sequence of concatenated features per token or per segment
        B, T, Din = F_seq.shape
        x = self.input_proj(F_seq)          # [B, T, n_qubits]
        x = x.reshape(B * T, -1)            # [B*T, n_qubits]
        # x = self.vqc(x)
        if self.use_quantum:
            x = self.vqc(x)                     # [B*T, n_qubits]
        x = x.reshape(B, T, -1)             # [B, T, n_qubits]
        out, _ = self.lstm(x)
        h = self.drop(out[:, -1, :])        # last time step
        return self.head_sent(h), self.head_cyber(h)
