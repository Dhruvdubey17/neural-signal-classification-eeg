"""1D convolutional network over raw multichannel epoch windows.

The network consumes the un-aggregated time series, so unlike the band-power
baselines it can in principle use temporal structure (desynchronisation onset,
waveform shape) that per-band integration discards.

The architecture follows the spatial-filter-then-temporal-filter decomposition
that works on small EEG corpora. A first 1x1 convolution mixes the 64
electrodes into a smaller set of spatial components - the learned analogue of
CSP - and the depthwise convolutions that follow act on each component's own
time course. Keeping the two factorised is what makes the model fit at all:
a dense Conv1d over 64 channels x kernel 7 costs ~28k parameters in the first
layer alone and memorises 540 training epochs outright.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src import config


class LogVarPool(nn.Module):
    """Global pooling by log mean-square: log band power of each feature map.

    Mean of the squared activations over time is the power of whatever the
    preceding convolution passed; the log compresses the roughly log-normal
    dynamic range of EEG power. This gives the network the same output
    non-linearity the hand-crafted features use, so it starts from a
    representation the task is known to be linearly separable in rather than
    having to discover it from scratch.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.log(x.pow(2).mean(dim=-1) + 1e-6)


class EEGCNN(nn.Module):
    """Spatial mixing -> stacked depthwise temporal blocks -> log-power head.

    Input is (batch, n_channels, n_samples) of raw volts. Per-epoch,
    per-channel standardisation happens inside ``forward`` so the same
    normalisation is baked into the exported ONNX graph and there is no
    train/serve skew from a separate scaler.
    """

    def __init__(self, n_channels: int, n_classes: int, dropout: float = 0.5, n_spatial: int = 32):
        super().__init__()
        width = n_spatial * 2

        # Both convolution stages are left linear (batch norm only, no
        # rectifier). A spatial filter for oscillatory power is a signed
        # weighted sum of electrodes and a band-pass is a signed FIR kernel;
        # a rectifier between them destroys the cancellation both depend on,
        # and the squaring in LogVarPool supplies the non-linearity instead.
        # Adding ELU here measurably collapses validation loss onto epoch ~3.
        self.spatial = nn.Sequential(
            nn.Conv1d(n_channels, n_spatial, kernel_size=1, bias=False),
            nn.BatchNorm1d(n_spatial),
        )

        # Depthwise temporal filters, two per spatial component. Kernel 25 at
        # 160 Hz spans ~156 ms, wide enough to resolve a mu/beta cycle.
        self.temporal = nn.Sequential(
            nn.Conv1d(n_spatial, width, kernel_size=25, padding=12, groups=n_spatial, bias=False),
            nn.BatchNorm1d(width),
        )

        self.pool = LogVarPool()
        # Dropout acts on the pooled log-power vector, i.e. it drops whole
        # component/band features - the same granularity at which the
        # classical models see the data.
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        # EEG amplitudes are ~1e-5 V and vary by electrode and session; the
        # epsilon guards flat channels, which occur in dropped electrodes.
        x = (x - mean) / (std + 1e-8)
        return self.head(self.pool(self.temporal(self.spatial(x))))


@dataclass
class TrainConfig:
    epochs: int = 150
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-2  # strong decay: ~900 epochs total is a small corpus
    patience: int = 25  # early-stopping patience on validation loss
    dropout: float = 0.5
    seed: int = config.SEED


def _loader(x, y, batch_size, shuffle, generator=None):
    tensors = TensorDataset(
        torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)
    )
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


def train_cnn(
    x_train, y_train, x_val, y_val, n_classes: int, cfg: TrainConfig | None = None, verbose: bool = True
):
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
                    print(
                        f"  early stop at epoch {epoch} (best {best_epoch}, val_loss {best_loss:.4f})"
                    )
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
