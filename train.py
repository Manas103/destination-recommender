"""
Run this once before launching the app:
    python train.py
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from data.generate_data import generate
from src.cf_model import CFModel
from src.content_model import ContentModel
from src.hybrid import HybridRanker, build_training_data

os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)
np.random.seed(42)

print("=" * 50)
print("Step 1/4  Generating travel data")
print("=" * 50)
if os.path.exists("data/ratings.csv"):
    print("  Found existing data — loading")
    ratings = pd.read_csv("data/ratings.csv")
    dest_df = pd.read_csv("data/destinations.csv")
else:
    ratings, dest_df, _ = generate()
    ratings.to_csv("data/ratings.csv", index=False)
    dest_df.to_csv("data/destinations.csv", index=False)

print(f"  {ratings['user_id'].nunique()} users | {len(dest_df)} destinations | {len(ratings):,} ratings")
print(f"  Like rate (rating >= 4): {(ratings['rating'] >= 4).mean():.1%}")

train_ratings, test_ratings = train_test_split(ratings, test_size=0.1, random_state=42)

print("\n" + "=" * 50)
print("Step 2/4  Training Collaborative Filtering (PyTorch MF)")
print("=" * 50)
cf = CFModel(n_factors=64, epochs=80)
cf.fit(train_ratings)
cf.save()

print("\n" + "=" * 50)
print("Step 3/4  Fitting Content-Based Model")
print("=" * 50)
cb = ContentModel()
cb.fit(dest_df)
cb.save()
print("  Content model fitted")

print("\n" + "=" * 50)
print("Step 4/4  Training LightGBM Hybrid Ranker")
print("=" * 50)
print("  Building training examples (CF + CB features for each candidate)...")
train_data = build_training_data(train_ratings, dest_df, cf, cb, neg_ratio=4)
print(f"  Training examples: {len(train_data):,} | Positive rate: {train_data['label'].mean():.1%}")

ranker = HybridRanker()
ranker.fit(train_data)
ranker.save()

fi = ranker.feature_importances()
print("\n  Feature importances (LightGBM):")
for feat, imp in fi.head(8).items():
    print(f"    {feat:<25} {imp:>6.0f}")

# Quick eval on held-out test set
print("\n  Evaluating on held-out test users...")
hit_at_5 = []
for user_id, grp in test_ratings.groupby("user_id"):
    liked = set(grp[grp["rating"] >= 4]["dest_id"].values)
    if not liked:
        continue
    rated_ids = set(grp["dest_id"].values)
    profile = cb.user_profile(train_ratings, user_id)
    cf_cands = cf.top_k(user_id, rated_ids, k=30)
    cb_cands = cb.top_k(train_ratings, user_id, rated_ids, k=30)
    dest_lookup = dest_df.set_index("id")
    user_mean = grp["rating"].mean()
    user_std = grp["rating"].std(ddof=0) or 0.0
    top = ranker.rank(cf_cands, cb_cands, dest_lookup, user_mean, user_std, len(grp))
    top_ids = set(top["dest_id"].values)
    hit_at_5.append(int(bool(top_ids & liked)))

print(f"  Hit@5: {np.mean(hit_at_5):.3f}  (fraction of users with a liked dest in top 5)")
print("\nDone. Run:  streamlit run app.py")
