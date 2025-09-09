# src/qlstm_vqc.py
from typing import Optional, Tuple
import torch
import torch.nn as nn
import pennylane as qml

# NEW: bring in the gate-wise cell
from .qlstm_cell import QLSTMCell


class VQCLayer(nn.Module):
    """Simple VQC layer: angle encoding + trainable entangling layers + expectation of PauliZ."""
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
        # x: [B, n_qubits]
        if x.dim() != 2 or x.size(1) != self.n_qubits:
            raise ValueError(f"Expected [B, {self.n_qubits}] got {tuple(x.shape)}")
        outs = [self.qlayer(x[i]) for i in range(x.size(0))]
        z = torch.stack(outs, dim=0)  # [B, n_qubits]
        return self.proj(z)


class QLSTMClassifier(nn.Module):
    """
    Hybrid classifier:
      - Projects per-time-step features to n_qubits.
      - If self.use_quantum == True: uses gate-wise QLSTMCell (Di Sipio).
      - Else: uses classical nn.LSTM.
    Heads are identical either way.
    """
    def __init__(self, input_dim: int, hidden_size: int, dropout: float, n_qubits: int, depth: int, tasks: dict,
                 qml_device: str = "default.qubit"):
        super().__init__()
        # public flag toggled by HQMLBOModel from cfg["quantum"]["enabled"]
        self.use_quantum: bool = True

        self.input_proj = nn.Linear(input_dim, n_qubits)   # [Din] -> [n_qubits] per time step
        self.drop = nn.Dropout(dropout)
        self.head_sent = nn.Linear(hidden_size, tasks.get("sentiment_classes", 6))
        self.head_cyber = nn.Linear(hidden_size, tasks.get("cyber_classes", 2))

        # RNN core: pick one at runtime
        self.n_qubits = n_qubits
        self.hidden_size = hidden_size
        self.depth = depth
        self.qml_device = qml_device

        # Classical fallback
        self._lstm = nn.LSTM(input_size=n_qubits, hidden_size=hidden_size, num_layers=1, batch_first=True)

        # Quantum cell (gate-wise) — created on demand in forward to avoid device init cost if disabled
        self._qlstm_cell: Optional[QLSTMCell] = None

    def _ensure_qlstm(self, device: torch.device):
        if self._qlstm_cell is None:
            self._qlstm_cell = QLSTMCell(
                input_size=self.n_qubits,
                hidden_size=self.hidden_size,
                n_qubits=self.n_qubits,
                n_qlayers=self.depth,         # map 'depth' -> gate blocks
                batch_first=True,
                return_sequences=True,
                return_state=False,
                qml_device=self.qml_device,
                torch_device=device,
            ).to(device)

    def _run_core(self, x_proj: torch.Tensor, device: torch.device) -> torch.Tensor:
        """
        x_proj: [B, T, n_qubits] after input_proj
        returns: [B, T, hidden_size]
        """
        if self.use_quantum:
            self._ensure_qlstm(device)
            out_seq = self._qlstm_cell(x_proj)           # [B, T, H]
        else:
            out_seq, _ = self._lstm(x_proj)              # [B, T, H]
        return out_seq

    def forward(self, F_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        F_seq: [B, T, Din] sequence (hash-chunked or tokens -> per-step features)
        """
        device = F_seq.device
        B, T, Din = F_seq.shape

        # Per-step projection to qubits
        x = self.input_proj(F_seq)                       # [B, T, n_qubits]

        # Core (quantum cell or classical LSTM)
        out = self._run_core(x, device)                  # [B, T, H]

        # Classification on last time step
        h_last = self.drop(out[:, -1, :])                # [B, H]
        return self.head_sent(h_last), self.head_cyber(h_last)
