"""
Generates a synthetic travel interaction dataset with 800 users, 30 destinations,
and ~10,000 ratings. User archetypes drive realistic rating patterns.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

DESTINATIONS = [
    {"id": 0,  "name": "Bali",          "region": "Asia",          "cost": 2, "culture": 4, "nature": 5, "nightlife": 3, "beach": 5, "ski": 0, "type": "tropical"},
    {"id": 1,  "name": "Tokyo",         "region": "Asia",          "cost": 4, "culture": 5, "nature": 3, "nightlife": 5, "beach": 1, "ski": 2, "type": "urban"},
    {"id": 2,  "name": "Paris",         "region": "Europe",        "cost": 4, "culture": 5, "nature": 2, "nightlife": 4, "beach": 1, "ski": 1, "type": "urban"},
    {"id": 3,  "name": "Queenstown",    "region": "Oceania",       "cost": 3, "culture": 2, "nature": 5, "nightlife": 3, "beach": 2, "ski": 5, "type": "adventure"},
    {"id": 4,  "name": "Cancun",        "region": "Americas",      "cost": 2, "culture": 3, "nature": 3, "nightlife": 5, "beach": 5, "ski": 0, "type": "tropical"},
    {"id": 5,  "name": "Amsterdam",     "region": "Europe",        "cost": 4, "culture": 4, "nature": 2, "nightlife": 5, "beach": 1, "ski": 0, "type": "urban"},
    {"id": 6,  "name": "Banff",         "region": "Americas",      "cost": 3, "culture": 2, "nature": 5, "nightlife": 2, "beach": 0, "ski": 5, "type": "adventure"},
    {"id": 7,  "name": "Santorini",     "region": "Europe",        "cost": 4, "culture": 4, "nature": 3, "nightlife": 3, "beach": 5, "ski": 0, "type": "tropical"},
    {"id": 8,  "name": "New York",      "region": "Americas",      "cost": 5, "culture": 5, "nature": 1, "nightlife": 5, "beach": 1, "ski": 0, "type": "urban"},
    {"id": 9,  "name": "Machu Picchu",  "region": "Americas",      "cost": 2, "culture": 5, "nature": 5, "nightlife": 2, "beach": 0, "ski": 0, "type": "adventure"},
    {"id": 10, "name": "Maldives",      "region": "Asia",          "cost": 5, "culture": 2, "nature": 4, "nightlife": 2, "beach": 5, "ski": 0, "type": "tropical"},
    {"id": 11, "name": "Zermatt",       "region": "Europe",        "cost": 5, "culture": 3, "nature": 5, "nightlife": 2, "beach": 0, "ski": 5, "type": "adventure"},
    {"id": 12, "name": "Bangkok",       "region": "Asia",          "cost": 1, "culture": 4, "nature": 2, "nightlife": 5, "beach": 2, "ski": 0, "type": "urban"},
    {"id": 13, "name": "Costa Rica",    "region": "Americas",      "cost": 2, "culture": 3, "nature": 5, "nightlife": 3, "beach": 4, "ski": 0, "type": "adventure"},
    {"id": 14, "name": "Barcelona",     "region": "Europe",        "cost": 3, "culture": 5, "nature": 2, "nightlife": 5, "beach": 4, "ski": 0, "type": "urban"},
    {"id": 15, "name": "Cape Town",     "region": "Africa",        "cost": 2, "culture": 4, "nature": 5, "nightlife": 4, "beach": 5, "ski": 0, "type": "adventure"},
    {"id": 16, "name": "Reykjavik",     "region": "Europe",        "cost": 5, "culture": 3, "nature": 5, "nightlife": 3, "beach": 1, "ski": 2, "type": "adventure"},
    {"id": 17, "name": "Dubai",         "region": "Middle East",   "cost": 4, "culture": 3, "nature": 1, "nightlife": 4, "beach": 4, "ski": 1, "type": "urban"},
    {"id": 18, "name": "Kyoto",         "region": "Asia",          "cost": 3, "culture": 5, "nature": 4, "nightlife": 2, "beach": 0, "ski": 1, "type": "urban"},
    {"id": 19, "name": "Tulum",         "region": "Americas",      "cost": 2, "culture": 3, "nature": 4, "nightlife": 4, "beach": 5, "ski": 0, "type": "tropical"},
    {"id": 20, "name": "Patagonia",     "region": "Americas",      "cost": 3, "culture": 2, "nature": 5, "nightlife": 1, "beach": 2, "ski": 3, "type": "adventure"},
    {"id": 21, "name": "Seoul",         "region": "Asia",          "cost": 3, "culture": 5, "nature": 2, "nightlife": 5, "beach": 1, "ski": 2, "type": "urban"},
    {"id": 22, "name": "Amalfi Coast",  "region": "Europe",        "cost": 4, "culture": 5, "nature": 4, "nightlife": 3, "beach": 5, "ski": 0, "type": "tropical"},
    {"id": 23, "name": "Marrakech",     "region": "Africa",        "cost": 1, "culture": 5, "nature": 2, "nightlife": 3, "beach": 1, "ski": 0, "type": "urban"},
    {"id": 24, "name": "Swiss Alps",    "region": "Europe",        "cost": 5, "culture": 3, "nature": 5, "nightlife": 2, "beach": 0, "ski": 5, "type": "adventure"},
    {"id": 25, "name": "Phi Phi",       "region": "Asia",          "cost": 1, "culture": 2, "nature": 4, "nightlife": 4, "beach": 5, "ski": 0, "type": "tropical"},
    {"id": 26, "name": "Rome",          "region": "Europe",        "cost": 3, "culture": 5, "nature": 2, "nightlife": 4, "beach": 2, "ski": 0, "type": "urban"},
    {"id": 27, "name": "Whistler",      "region": "Americas",      "cost": 4, "culture": 2, "nature": 5, "nightlife": 3, "beach": 0, "ski": 5, "type": "adventure"},
    {"id": 28, "name": "Havana",        "region": "Americas",      "cost": 1, "culture": 5, "nature": 2, "nightlife": 4, "beach": 4, "ski": 0, "type": "urban"},
    {"id": 29, "name": "Phuket",        "region": "Asia",          "cost": 1, "culture": 3, "nature": 3, "nightlife": 5, "beach": 5, "ski": 0, "type": "tropical"},
]

DEST_DF = pd.DataFrame(DESTINATIONS).set_index("id")

# Archetype: (preference weights over features)
# Keys match DEST_DF columns
ARCHETYPES = {
    "beach_lover":      {"beach": 5, "nature": 3, "culture": 2, "nightlife": 2, "ski": 0, "cost": -2},
    "culture_seeker":   {"culture": 5, "nightlife": 3, "nature": 2, "beach": 1, "ski": 0, "cost": -1},
    "adventure_seeker": {"nature": 5, "ski": 3, "culture": 2, "beach": 2, "nightlife": 1, "cost": -3},
    "party_traveler":   {"nightlife": 5, "beach": 3, "culture": 2, "nature": 1, "ski": 0, "cost": -2},
    "luxury_traveler":  {"cost": 4, "culture": 4, "beach": 3, "nightlife": 3, "nature": 2, "ski": 1},
    "budget_explorer":  {"cost": -5, "culture": 3, "nature": 3, "beach": 2, "nightlife": 2, "ski": 0},
    "ski_enthusiast":   {"ski": 5, "nature": 4, "culture": 2, "beach": 0, "nightlife": 2, "cost": -1},
    "city_hopper":      {"culture": 4, "nightlife": 5, "beach": 1, "nature": 1, "ski": 0, "cost": -1},
}

FEATURE_COLS = ["cost", "culture", "nature", "nightlife", "beach", "ski"]
N_USERS = 800
N_DEST = len(DESTINATIONS)


def archetype_score(dest_id: int, archetype: str) -> float:
    weights = ARCHETYPES[archetype]
    dest = DEST_DF.loc[dest_id]
    score = sum(weights.get(f, 0) * dest[f] for f in FEATURE_COLS)
    return score


def generate(n_users: int = N_USERS, avg_ratings: int = 13):
    archetype_names = list(ARCHETYPES.keys())
    archetype_probs = [0.15, 0.15, 0.15, 0.12, 0.10, 0.13, 0.10, 0.10]
    user_archetypes = np.random.choice(archetype_names, size=n_users, p=archetype_probs)

    records = []
    for uid in range(n_users):
        archetype = user_archetypes[uid]
        # Sample ~avg_ratings destinations for this user
        n_rated = max(5, np.random.poisson(avg_ratings))
        dest_ids = np.random.choice(N_DEST, size=min(n_rated, N_DEST), replace=False)

        for did in dest_ids:
            true_score = archetype_score(did, archetype)
            # Convert to rating 1–5 with noise
            # true_score range is roughly [-25, +25]; normalize
            raw = true_score / 10.0 + np.random.normal(0, 0.6)
            rating = int(np.clip(round(raw + 3), 1, 5))
            records.append({
                "user_id": uid,
                "dest_id": int(did),
                "rating": rating,
                "archetype": archetype,
            })

    ratings_df = pd.DataFrame(records)
    return ratings_df, DEST_DF.reset_index(), user_archetypes


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    ratings, dests, archetypes = generate()
    ratings.to_csv("data/ratings.csv", index=False)
    dests.to_csv("data/destinations.csv", index=False)
    pd.Series(archetypes).to_csv("data/user_archetypes.csv", index=False, header=["archetype"])
    print(f"Users: {ratings['user_id'].nunique()}")
    print(f"Destinations: {ratings['dest_id'].nunique()}")
    print(f"Ratings: {len(ratings)} | Sparsity: {1 - len(ratings)/(800*30):.1%}")
    print(f"Rating distribution:\n{ratings['rating'].value_counts().sort_index()}")
