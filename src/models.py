import umap.umap_ as umap
from sklearn.decomposition import PCA
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out


class DimensionalityReducer:
    def __init__(self, n_components=2, device=None):
        self.n_components = n_components
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def run_pca(self, X):
        pca = PCA(n_components=self.n_components)
        return pca.fit_transform(X)

    def run_umap(self, X, n_neighbors=15, min_dist=0.1):
        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            n_components=self.n_components,
            random_state=42,
        )
        return reducer.fit_transform(X)

    def train_autoencoder(self, X, epochs=50, batch_size=16, lr=0.005):
        """
        Train a simple stacked autoencoder using PyTorch and return the latent representation
        along with a list of epoch losses.
        """
        X_np = np.asarray(X, dtype=np.float32)
        input_dim = X_np.shape[1]

        model = Autoencoder(input_dim=input_dim, latent_dim=self.n_components).to(
            self.device
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        dataset = TensorDataset(torch.from_numpy(X_np))
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        losses = []
        model.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch in dataloader:
                xb = batch[0].to(self.device)
                optimizer.zero_grad()
                recon = model(xb)
                loss = loss_fn(recon, xb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * xb.size(0)
            epoch_loss /= len(X_np)
            losses.append(epoch_loss)

        model.eval()
        with torch.no_grad():
            X_tensor = torch.from_numpy(X_np).to(self.device)
            latent = model.encoder(X_tensor).cpu().numpy()

        return latent, losses
