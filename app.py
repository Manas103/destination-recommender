import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os

from src.cf_model import CFModel
from src.content_model import ContentModel
from src.hybrid import HybridRanker

st.set_page_config(
    page_title="Travel Destination Recommender",
    page_icon="🌍",
    layout="wide",
)

REGION_EMOJI = {
    "Asia": "🌏", "Europe": "🏰", "Americas": "🌎",
    "Africa": "🌍", "Oceania": "🦘", "Middle East": "🕌",
}
TYPE_EMOJI = {"tropical": "🌴", "urban": "🏙", "adventure": "🏔"}
FEATURE_LABELS = {
    "cf_score": "CF Match Score",
    "cb_score": "Content Match",
    "culture": "Culture",
    "nature": "Nature / Outdoors",
    "nightlife": "Nightlife",
    "beach": "Beach",
    "ski": "Ski / Snow",
    "cost": "Budget-Friendly",
}


def check_trained():
    if not os.path.exists("models/cf_model.pt"):
        st.error("Models not trained yet. Run `python train.py` first.")
        st.stop()


@st.cache_resource
def load_models():
    ratings = pd.read_csv("data/ratings.csv")
    dest_df = pd.read_csv("data/destinations.csv")

    cf = CFModel()
    cf.load()
    cb = ContentModel()
    cb.load(dest_df)
    ranker = HybridRanker()
    ranker.load()
    return cf, cb, ranker, ratings, dest_df


def star_bar(score: float, max_score: float = 5.0) -> str:
    filled = int(round(score / max_score * 5))
    return "★" * filled + "☆" * (5 - filled)


def recommend(user_id, cf, cb, ranker, ratings, dest_df, k=5):
    user_ratings = ratings[ratings["user_id"] == user_id]
    rated_ids = set(user_ratings["dest_id"].values)
    dest_lookup = dest_df.set_index("id")
    user_mean = user_ratings["rating"].mean() if not user_ratings.empty else 3.0
    user_std = user_ratings["rating"].std(ddof=0) or 0.0

    cf_cands = cf.top_k(user_id, rated_ids, k=30)
    cb_cands = cb.top_k(ratings, user_id, rated_ids, k=30)
    top = ranker.rank(cf_cands, cb_cands, dest_lookup, user_mean, user_std, len(user_ratings), k=k)
    return top, user_ratings, dest_lookup


check_trained()
cf, cb, ranker, ratings, dest_df = load_models()

st.title("🌍 Travel Destination Recommender")
st.caption(
    "Hybrid ML recommender: PyTorch Matrix Factorization (collaborative filtering) "
    "+ cosine-similarity content-based model re-ranked by LightGBM."
)

tab1, tab2, tab3 = st.tabs(["✈ Get Recommendations", "📊 Model Insights", "🗺 Explore Destinations"])

# ── Tab 1: Recommendations ────────────────────────────────────────────────────
with tab1:
    col_left, col_right = st.columns([1, 2])

    with col_left:
        st.subheader("Select a User")
        user_id = st.number_input(
            "User ID (0–799)", min_value=0, max_value=799, value=42, step=1
        )

        user_data = ratings[ratings["user_id"] == user_id]
        archetype_map = {}
        if os.path.exists("data/user_archetypes.csv"):
            archetypes = pd.read_csv("data/user_archetypes.csv")["archetype"]
            if user_id < len(archetypes):
                archetype_map[user_id] = archetypes.iloc[user_id]

        if user_id in archetype_map:
            st.info(f"Travel style: **{archetype_map[user_id].replace('_', ' ').title()}**")

        st.markdown("**Past trips:**")
        if user_data.empty:
            st.write("No travel history found.")
        else:
            dest_lookup_disp = dest_df.set_index("id")
            for _, row in user_data.sort_values("rating", ascending=False).iterrows():
                dest = dest_lookup_disp.loc[int(row["dest_id"])]
                emoji = TYPE_EMOJI.get(dest["type"], "📍")
                st.write(f"{emoji} **{dest['name']}** — {star_bar(row['rating'])}")

        n_recs = st.slider("Number of recommendations", 3, 10, 5)

    with col_right:
        st.subheader("Recommended For You")
        if st.button("🔮 Get Recommendations", type="primary"):
            with st.spinner("Computing recommendations..."):
                top, user_ratings_df, dest_lookup = recommend(
                    user_id, cf, cb, ranker, ratings, dest_df, k=n_recs
                )

            for rank_i, (_, row) in enumerate(top.iterrows(), 1):
                did = int(row["dest_id"])
                dest = dest_lookup.loc[did]
                r_emoji = REGION_EMOJI.get(dest["region"], "🌐")
                t_emoji = TYPE_EMOJI.get(dest["type"], "📍")

                with st.container():
                    c1, c2 = st.columns([3, 1])
                    with c1:
                        st.markdown(f"### {rank_i}. {t_emoji} {dest['name']}")
                        st.markdown(f"{r_emoji} **{dest['region']}** &nbsp;·&nbsp; {dest['type'].title()}")

                        # Feature bars
                        feat_cols = st.columns(3)
                        for i, feat in enumerate(["culture", "nature", "nightlife"]):
                            feat_cols[i].metric(
                                FEATURE_LABELS[feat],
                                star_bar(dest[feat]),
                            )
                        feat_cols2 = st.columns(3)
                        for i, feat in enumerate(["beach", "ski", "cost"]):
                            feat_cols2[i].metric(
                                FEATURE_LABELS[feat],
                                star_bar(dest[feat]),
                            )

                        # Why this recommendation
                        fi = ranker.feature_importances()
                        top_feats = fi.head(3).index.tolist()
                        reasons = []
                        for f in top_feats:
                            if f == "cf_score":
                                reasons.append("matches your travel taste pattern")
                            elif f == "cb_score":
                                reasons.append("similar to destinations you loved")
                            elif f in dest.index:
                                val = dest[f]
                                if val >= 4:
                                    reasons.append(f"high {FEATURE_LABELS.get(f, f).lower()} ({val}/5)")
                        if reasons:
                            st.caption("Why: " + " · ".join(reasons[:3]))

                    with c2:
                        st.metric("Match Score", f"{row['hybrid_score']:.0%}")
                        st.metric("CF Score", f"{row['cf_score']:.2f}/5")
                        cost_label = ["", "Budget", "Low", "Mid", "High", "Luxury"][int(dest["cost"])]
                        st.metric("Cost", cost_label)

                    st.divider()
        else:
            st.info("Press **Get Recommendations** to see your personalized destinations.")

# ── Tab 2: Model Insights ─────────────────────────────────────────────────────
with tab2:
    st.subheader("LightGBM Feature Importances")
    fi = ranker.feature_importances()
    fi_df = fi.reset_index().rename(columns={"index": "Feature", 0: "Importance"})
    fi_df.columns = ["Feature", "Importance"]
    fi_df["Feature"] = fi_df["Feature"].map(lambda x: FEATURE_LABELS.get(x, x))

    fig_fi = px.bar(
        fi_df.sort_values("Importance"),
        x="Importance", y="Feature", orientation="h",
        color="Importance", color_continuous_scale="Blues",
        title="What drives the hybrid ranker's decisions?",
    )
    fig_fi.update_coloraxes(showscale=False)
    st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("""
**How the hybrid model works:**
1. **Collaborative Filter (PyTorch MF)** — learns latent user and destination embeddings from 800 users × 30 destinations. Predicts a rating score for every unvisited destination.
2. **Content-Based Model** — builds a user taste profile as a weighted average of their visited destinations' features. Scores candidates by cosine similarity.
3. **LightGBM Ranker** — combines CF score, CB score, and destination features into a final "likelihood of liking" probability. Trained on positive (rated ≥ 4) vs. negative (unvisited) examples.
""")

    st.subheader("Rating Distribution Across All Users")
    fig_dist = px.histogram(
        ratings, x="rating", color="rating",
        color_discrete_sequence=px.colors.sequential.Blues[2:],
        title="Rating Distribution",
        labels={"rating": "Rating (1–5)", "count": "Count"},
    )
    st.plotly_chart(fig_dist, use_container_width=True)

# ── Tab 3: Destination Explorer ───────────────────────────────────────────────
with tab3:
    st.subheader("All 30 Destinations")

    region_filter = st.multiselect(
        "Filter by region",
        options=sorted(dest_df["region"].unique()),
        default=[],
    )
    view = dest_df if not region_filter else dest_df[dest_df["region"].isin(region_filter)]

    fig_radar_data = []
    for _, dest in view.iterrows():
        for feat in ["culture", "nature", "nightlife", "beach", "ski"]:
            fig_radar_data.append({"Destination": dest["name"], "Feature": feat, "Score": dest[feat]})

    fig_scatter = px.scatter(
        view,
        x="culture", y="nightlife",
        size="nature", color="region",
        hover_name="name",
        size_max=25,
        title="Destinations: Culture vs Nightlife (bubble size = Nature)",
        labels={"culture": "Culture Score", "nightlife": "Nightlife Score"},
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    display = view[["name", "region", "type", "cost", "culture", "nature", "nightlife", "beach", "ski"]].copy()
    display["type"] = display["type"].str.title()
    display["cost"] = display["cost"].map({1: "Budget", 2: "Low", 3: "Mid", 4: "High", 5: "Luxury"})
    st.dataframe(display, use_container_width=True, hide_index=True)
