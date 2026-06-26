"""
Matrix Factorization via PyTorch for collaborative filtering.
Learns latent user and destination embeddings from explicit ratings.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class MatrixFactorization(nn.Module):
    def __init__(self, n_users: int, n_items: int, n_factors: int = 64):
        super().__init__()
        self.user_factors = nn.Embedding(n_users, n_factors)
        self.item_factors = nn.Embedding(n_items, n_factors)
        self.user_bias = nn.Embedding(n_users, 1)
        self.item_bias = nn.Embedding(n_items, 1)
        self.global_bias = nn.Parameter(torch.tensor(3.0))

        nn.init.normal_(self.user_factors.weight, std=0.01)
        nn.init.normal_(self.item_factors.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        uf = self.user_factors(user_ids)
        if_ = self.item_factors(item_ids)
        ub = self.user_bias(user_ids).squeeze(1)
        ib = self.item_bias(item_ids).squeeze(1)
        return (uf * if_).sum(dim=1) + ub + ib + self.global_bias


class CFModel:
    def __init__(self, n_factors: int = 64, epochs: int = 80, lr: float = 5e-3,
                 weight_decay: float = 1e-4, device: str = "cpu"):
        self.n_factors = n_factors
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.device = device
        self.model = None
        self.n_users = None
        self.n_items = None

    def fit(self, ratings: pd.DataFrame):
        self.n_users = ratings["user_id"].max() + 1
        self.n_items = ratings["dest_id"].max() + 1

        users = torch.tensor(ratings["user_id"].values, dtype=torch.long)
        items = torch.tensor(ratings["dest_id"].values, dtype=torch.long)
        rts = torch.tensor(ratings["rating"].values, dtype=torch.float32)

        dataset = TensorDataset(users, items, rts)
        loader = DataLoader(dataset, batch_size=512, shuffle=True)

        self.model = MatrixFactorization(self.n_users, self.n_items, self.n_factors).to(self.device)
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        criterion = nn.MSELoss()

        self.model.train()
        for epoch in range(self.epochs):
            total = 0.0
            for ub, ib, rb in loader:
                ub, ib, rb = ub.to(self.device), ib.to(self.device), rb.to(self.device)
                optimizer.zero_grad()
                pred = self.model(ub, ib)
                loss = criterion(pred, rb)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(rb)
            if (epoch + 1) % 20 == 0:
                print(f"  [CF] Epoch {epoch+1:3d}/{self.epochs}  MSE={total/len(dataset):.4f}")

        self.model.eval()

    def predict(self, user_id: int, dest_ids: list[int]) -> np.ndarray:
        u = torch.tensor([user_id] * len(dest_ids), dtype=torch.long).to(self.device)
        d = torch.tensor(dest_ids, dtype=torch.long).to(self.device)
        with torch.no_grad():
            preds = self.model(u, d).cpu().numpy()
        return np.clip(preds, 1, 5)

    def top_k(self, user_id: int, rated_ids: set, k: int = 30) -> list[tuple[int, float]]:
        all_ids = [i for i in range(self.n_items) if i not in rated_ids]
        scores = self.predict(user_id, all_ids)
        ranked = sorted(zip(all_ids, scores), key=lambda x: x[1], reverse=True)
        return ranked[:k]

    def save(self, path: str = "models/cf_model.pt"):
        torch.save({
            "state_dict": self.model.state_dict(),
            "n_users": self.n_users,
            "n_items": self.n_items,
            "n_factors": self.n_factors,
        }, path)

    def load(self, path: str = "models/cf_model.pt"):
        ckpt = torch.load(path, map_location=self.device)
        self.n_users = ckpt["n_users"]
        self.n_items = ckpt["n_items"]
        self.n_factors = ckpt["n_factors"]
        self.model = MatrixFactorization(self.n_users, self.n_items, self.n_factors)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
