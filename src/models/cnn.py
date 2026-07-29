"""1D convolutional network over raw multichannel epoch windows.

The network consumes the un-aggregated time series, so unlike the band-power
baselines it can in principle use temporal structure (event-related
desynchronisation onset, waveform shape) that per-band integration discards.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src import config


class EEGCNN(nn.Module):
    """Stacked Conv1d blocks -> global average pooling -> small dense head.

    Input is (batch, n_channels, n_samples) of raw volts. Per-epoch,
    per-channel standardisation happens inside ``forward`` so that the same
    normalisation is baked into the exported ONNX graph and there is no
    train/serve skew from a separate scaler.
    """

    def __init__(self, n_channels: int, n_classes: int, dropout: float = 0.3):
        super().__init__()
        widths = [(n_channels, 64, 7), (64, 128, 5), (128, 128, 3)]
        blocks = []
        for i, (cin, cout, k) in enumerate(widths):
            blocks += [
                nn.Conv1d(cin, cout, kernel_size=k, padding=k // 2, bias=False),
                nn.BatchNorm1d(cout),
                nn.ReLU(inplace=True),
            ]
            # Pool between blocks only; the last block hands its full-rate
            # activations to the global pool.
            if i < len(widths) - 1:
                blocks += [nn.MaxPool1d(4), nn.Dropout(dropout)]
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(widths[-1][1], 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        # EEG amplitudes are ~1e-5 V and vary by electrode and session; the
        # epsilon guards flat channels, which occur in dropped electrodes.
        x = (x - mean) / (std + 1e-8)
        return self.head(self.pool(self.features(x)))


@dataclass
class TrainConfig:
    epochs: int = 100
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 15  # early-stopping patience on validation loss
    dropout: float = 0.3
    seed: int = config.SEED


def _loader(x, y, batch_size, shuffle, generator=None):
    tensors = TensorDataset(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long))
    return DataLoader(tensors, batch_size=batch_size, shuffle=shuffle, generator=generator)


@torch.no_grad()
def _evaluate(model, loader, criterion, device):
    model.eval()
    loss, correct, n = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss += criterion(logits, yb).item() * len(yb)
        correct += (logits.argmax(1) == yb).sum().item()
        n += len(yb)
    return loss / max(n, 1), correct / max(n, 1)


def train_cnn(x_train, y_train, x_val, y_val, n_classes: int, cfg: TrainConfig | None = None, verbose: bool = True):
    """Train with early stopping on validation loss; returns the best-epoch weights."""
    cfg = cfg or TrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cpu")

    model = EEGCNN(x_train.shape[1], n_classes, dropout=cfg.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    generator = torch.Generator().manual_seed(cfg.seed)
    train_loader = _loader(x_train, y_train, cfg.batch_size, True, generator)
    val_loader = _loader(x_val, y_val, cfg.batch_size, False)

    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimiser.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimiser.step()

        val_loss, val_acc = _evaluate(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "val_loss": val_loss, "val_acc": val_acc})
        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"  epoch {epoch:3d}  val_loss {val_loss:.4f}  val_acc {val_acc:.3f}")

        if val_loss < best_loss - 1e-4:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= cfg.patience:
                if verbose:
                    print(f"  early stop at epoch {epoch} (best {best_epoch}, val_loss {best_loss:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict(model, x, batch_size: int = 128) -> np.ndarray:
    model.eval()
    out = [
        model(torch.as_tensor(x[i : i + batch_size], dtype=torch.float32)).argmax(1).numpy()
        for i in range(0, len(x), batch_size)
    ]
    return np.concatenate(out) if out else np.empty(0, dtype=int)
