import copy
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Autoencoder(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 4),
        )
        self.decoder = nn.Sequential(
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def train_autoencoder(x_scaled, epochs=30, batch_size=1024, lr=0.001, weight_decay=1e-5, seed=42):
    seed_everything(seed)
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training_frame = x_scaled.sample(n=min(50000, len(x_scaled)), random_state=seed)
    tensor = torch.tensor(training_frame.values.astype(np.float32), dtype=torch.float32)
    loader = DataLoader(TensorDataset(tensor), batch_size=batch_size, shuffle=True)
    model = Autoencoder(tensor.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    history = []
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            reconstructed = model(batch)
            loss = loss_fn(reconstructed, batch)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        mean_loss = total / len(tensor)
        history.append({"epoch": epoch, "train_mse": mean_loss})
        if mean_loss < best_loss:
            best_loss = mean_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model, history, device


def reconstruction_errors(model, x_scaled, device):
    with torch.no_grad():
        tensor = torch.tensor(x_scaled.values.astype(np.float32), dtype=torch.float32).to(device)
        reconstructed = model(tensor).cpu().numpy()
    original = x_scaled.values.astype(np.float32)
    feature_errors = np.square(original - reconstructed)
    mean_errors = feature_errors.mean(axis=1)
    return mean_errors, feature_errors, reconstructed


def save_model(model, path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
