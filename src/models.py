from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, TensorDataset
import umap.umap_ as umap


class Autoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        out = self.decoder(z)
        return out


def _train_autoencoder(
    X: np.ndarray,
    n_components: int,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 0.01,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    X_np = np.asarray(X, dtype=np.float32)
    input_dim = X_np.shape[1]

    model = Autoencoder(input_dim=input_dim, latent_dim=n_components).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    dataset = TensorDataset(torch.from_numpy(X_np))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    losses = []
    best = float("inf")
    patience = 5
    stall = 0
    model.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        for batch in dataloader:
            xb = batch[0].to(device)
            optimizer.zero_grad()
            recon = model(xb)
            loss = loss_fn(recon, xb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
        epoch_loss /= len(X_np)
        losses.append(epoch_loss)
        if epoch_loss + 1e-4 < best:
            best = epoch_loss
            stall = 0
        else:
            stall += 1
            if stall >= patience:
                break

    model.eval()
    with torch.no_grad():
        latent = model.encoder(torch.from_numpy(X_np).to(device)).cpu().numpy()

    reducer_info = {
        "method": "Autoencoder",
        "model": model.cpu(),
        "device": "cpu",
        "losses": losses,
    }
    return latent, reducer_info


def reduce_dimension(
    X: np.ndarray,
    method: str = "PCA",
    n_components: int = 2,
    umap_params: Optional[Dict[str, Any]] = None,
    ae_params: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Giảm chiều dữ liệu và trả về mô hình đã huấn luyện để suy diễn điểm mới."""
    method_upper = method.upper()
    if method_upper == "PCA":
        model = PCA(n_components=n_components, random_state=42)
        reduced = model.fit_transform(X)
        return reduced, {"method": "PCA", "model": model}

    if method_upper == "UMAP":
        params = umap_params or {}
        reducer = umap.UMAP(
            n_neighbors=params.get("n_neighbors", 15),
            min_dist=params.get("min_dist", 0.1),
            n_components=n_components,
            random_state=42,
            transform_seed=42,
        )
        reduced = reducer.fit_transform(X)
        return reduced, {"method": "UMAP", "model": reducer}

    if method_upper in {"AUTOENCODER", "STACKED AUTOENCODER"}:
        params = ae_params or {}
        reduced, info = _train_autoencoder(
            X,
            n_components=n_components,
            epochs=params.get("epochs", 30),
            batch_size=params.get("batch_size", 32),
            lr=params.get("lr", 0.01),
        )
        return reduced, info

    raise ValueError("method phải là PCA, UMAP, hoặc Autoencoder.")


def transform_with_reducer(X: np.ndarray, reducer_info: Dict[str, Any]) -> np.ndarray:
    """Suy diễn điểm mới bằng cùng mô hình giảm chiều đã huấn luyện."""
    method = reducer_info["method"]
    if method == "PCA":
        return reducer_info["model"].transform(X)
    if method == "UMAP":
        return reducer_info["model"].transform(X)
    if method == "Autoencoder":
        model: Autoencoder = reducer_info["model"]
        with torch.no_grad():
            tensor = torch.from_numpy(np.asarray(X, dtype=np.float32))
            return model.encoder(tensor).cpu().numpy()
    raise ValueError("Không nhận diện được phương pháp giảm chiều.")
