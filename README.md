# Travel Destination Recommender

End-to-end hybrid recommendation system that suggests travel destinations based on user preference history. Combines PyTorch matrix factorization (collaborative filtering), cosine-similarity content-based filtering, and a LightGBM re-ranker into a three-stage pipeline — the same architecture used in production recommendation systems at major consumer companies.

## Architecture

```
User Travel History
        │
        ├── Matrix Factorization (PyTorch) ──► CF Score + 30 Candidates
        │       Latent embeddings (64-dim)
        │
        ├── Content-Based Model ──────────────► CB Score + 30 Candidates
        │       User taste profile (cosine sim)
        │
        └── LightGBM Re-Ranker ───────────────► Top-K Recommendations
                (CF score, CB score,                  + "Why this?" explanation
                 dest features, user stats)
```

**Stage 1 — Collaborative Filtering (PyTorch MF)**
Learns 64-dimensional latent embeddings for 800 users and 30 destinations via gradient descent (Adam, MSE loss, L2 regularization). Predicts expected rating for every unvisited destination.

**Stage 2 — Content-Based Filtering**
Builds a user taste profile as a rating-weighted mean of visited destination feature vectors (culture, nature, nightlife, beach, ski, cost). Scores candidates by cosine similarity.

**Stage 3 — LightGBM Re-Ranker**
Trained on (user, destination) pairs with binary labels (liked = rating ≥ 4 vs. unvisited negative examples, 4:1 ratio). Features: CF score, CB score, all destination features, user aggregate stats. Outputs a final "likelihood of liking" score used for ranking.

## Setup

```bash
pip install -r requirements.txt
python train.py       # ~1 min, generates data + trains all three models
streamlit run app.py  # launches at localhost:8501
```

## App Features

- **Personalized recommendations** with match scores and "why this destination?" explanations
- **User travel history** panel showing past trips and star ratings
- **LightGBM feature importance** chart showing what drives recommendations
- **Destination explorer** — interactive scatter plot and filterable table of all 30 destinations

## Dataset

Synthetic travel rating data generated with realistic user archetypes (beach lover, culture seeker, adventure seeker, party traveler, luxury traveler, budget explorer, ski enthusiast, city hopper). 800 users × 30 destinations × ~10,000 ratings.

| Stat | Value |
|------|-------|
| Users | 800 |
| Destinations | 30 (real cities) |
| Ratings | ~10,400 |
| Sparsity | ~57% |
| Like rate (≥4) | ~48% |

## Docker

```bash
docker build -t destination-recommender .
docker run -p 8501:8501 destination-recommender
```

## Tech Stack

Python · PyTorch · LightGBM · scikit-learn · Streamlit · Plotly · Pandas · NumPy
