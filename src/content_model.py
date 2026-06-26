"""
Content-based filtering: builds a user profile from their rated destinations
and scores unseen destinations by cosine similarity to that profile.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
import joblib

FEATURE_COLS = ["cost", "culture", "nature", "nightlife", "beach", "ski"]


class ContentModel:
    def __init__(self):
        self.scaler = MinMaxScaler()
        self.dest_features: np.ndarray = None
        self.dest_df: pd.DataFrame = None

    def fit(self, dest_df: pd.DataFrame):
        self.dest_df = dest_df.set_index("id") if "id" in dest_df.columns else dest_df
        X = self.dest_df[FEATURE_COLS].values.astype(float)
        self.dest_features = self.scaler.fit_transform(X)

    def user_profile(self, ratings: pd.DataFrame, user_id: int) -> np.ndarray:
        user_ratings = ratings[ratings["user_id"] == user_id]
        if user_ratings.empty:
            return np.zeros(len(FEATURE_COLS))

        # Weighted mean of visited destination features (weight = rating deviation from 3)
        weights = np.clip(user_ratings["rating"].values - 3.0, 0.1, 5.0)
        dest_ids = user_ratings["dest_id"].values
        feats = self.dest_features[dest_ids]
        profile = np.average(feats, weights=weights, axis=0)
        return profile

    def score(self, user_profile: np.ndarray, candidate_ids: list[int]) -> np.ndarray:
        candidate_feats = self.dest_features[candidate_ids]
        sims = cosine_similarity(user_profile.reshape(1, -1), candidate_feats)[0]
        return sims

    def top_k(
        self, ratings: pd.DataFrame, user_id: int, rated_ids: set, k: int = 30
    ) -> list[tuple[int, float]]:
        profile = self.user_profile(ratings, user_id)
        all_ids = [i for i in range(len(self.dest_df)) if i not in rated_ids]
        scores = self.score(profile, all_ids)
        ranked = sorted(zip(all_ids, scores), key=lambda x: x[1], reverse=True)
        return ranked[:k]

    def save(self, path: str = "models/content_model.pkl"):
        joblib.dump({"scaler": self.scaler, "dest_features": self.dest_features}, path)

    def load(self, dest_df: pd.DataFrame, path: str = "models/content_model.pkl"):
        data = joblib.load(path)
        self.scaler = data["scaler"]
        self.dest_features = data["dest_features"]
        self.dest_df = dest_df.set_index("id") if "id" in dest_df.columns else dest_df
