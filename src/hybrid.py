"""
LightGBM re-ranker: takes CF and content-based candidate scores as features
and learns to rank destinations based on whether a user liked them (rating >= 4).

This is a Learning-to-Rank (L2R) approach — the same paradigm used in production
recommendation systems at most large consumer companies.
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
import joblib

FEATURE_COLS = ["cost", "culture", "nature", "nightlife", "beach", "ski"]
MODEL_FEATURES = ["cf_score", "cb_score"] + FEATURE_COLS + [
    "user_mean_rating", "user_rating_std", "user_n_ratings"
]


def build_training_data(
    ratings: pd.DataFrame,
    dest_df: pd.DataFrame,
    cf_model,
    cb_model,
    neg_ratio: int = 4,
) -> pd.DataFrame:
    dest_lookup = dest_df.set_index("id")
    records = []

    for user_id, grp in ratings.groupby("user_id"):
        rated_ids = set(grp["dest_id"].values)
        liked_ids = set(grp[grp["rating"] >= 4]["dest_id"].values)

        user_mean = grp["rating"].mean()
        user_std = grp["rating"].std(ddof=0)
        user_n = len(grp)

        profile = cb_model.user_profile(ratings, user_id)

        # Positive examples: destinations the user liked
        pos_ids = list(liked_ids)
        # Negative examples: random unvisited destinations
        unvisited = [i for i in range(len(dest_lookup)) if i not in rated_ids]
        n_neg = min(len(unvisited), len(pos_ids) * neg_ratio)
        neg_ids = list(np.random.choice(unvisited, size=n_neg, replace=False))

        all_candidates = [(did, 1) for did in pos_ids] + [(did, 0) for did in neg_ids]

        if not all_candidates:
            continue

        cand_ids = [c[0] for c in all_candidates]
        labels = [c[1] for c in all_candidates]

        cf_scores = cf_model.predict(user_id, cand_ids)
        cb_scores = cb_model.score(profile, cand_ids)

        for idx, (did, label) in enumerate(all_candidates):
            dest = dest_lookup.loc[did]
            records.append({
                "user_id": user_id,
                "dest_id": did,
                "label": label,
                "cf_score": float(cf_scores[idx]),
                "cb_score": float(cb_scores[idx]),
                **{f: float(dest[f]) for f in FEATURE_COLS},
                "user_mean_rating": user_mean,
                "user_rating_std": user_std if not np.isnan(user_std) else 0.0,
                "user_n_ratings": user_n,
            })

    return pd.DataFrame(records)


class HybridRanker:
    def __init__(self):
        self.model = None

    def fit(self, train_df: pd.DataFrame):
        X = train_df[MODEL_FEATURES].values
        y = train_df["label"].values

        X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.15, random_state=42)

        self.model = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        self.model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(period=-1)],
        )

    def rank(
        self,
        cf_candidates: list[tuple[int, float]],
        cb_candidates: list[tuple[int, float]],
        dest_lookup: pd.DataFrame,
        user_mean: float,
        user_std: float,
        user_n: int,
        k: int = 5,
    ) -> pd.DataFrame:
        # Merge candidate sets, keeping best CF/CB score per destination
        cf_map = dict(cf_candidates)
        cb_map = dict(cb_candidates)
        all_ids = list(set(cf_map) | set(cb_map))

        rows = []
        for did in all_ids:
            dest = dest_lookup.loc[did]
            rows.append({
                "dest_id": did,
                "cf_score": cf_map.get(did, 0.0),
                "cb_score": cb_map.get(did, 0.0),
                **{f: float(dest[f]) for f in FEATURE_COLS},
                "user_mean_rating": user_mean,
                "user_rating_std": user_std,
                "user_n_ratings": user_n,
            })

        feat_df = pd.DataFrame(rows)
        X = feat_df[MODEL_FEATURES].values
        probs = self.model.predict_proba(X)[:, 1]
        feat_df["hybrid_score"] = probs

        top = feat_df.nlargest(k, "hybrid_score")
        return top[["dest_id", "cf_score", "cb_score", "hybrid_score"] + FEATURE_COLS]

    def feature_importances(self) -> pd.Series:
        return pd.Series(
            self.model.feature_importances_,
            index=MODEL_FEATURES,
        ).sort_values(ascending=False)

    def save(self, path: str = "models/hybrid_ranker.pkl"):
        joblib.dump(self.model, path)

    def load(self, path: str = "models/hybrid_ranker.pkl"):
        self.model = joblib.load(path)
