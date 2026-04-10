"""
app.py
======
Main Streamlit application for the Movie Recommendation System.

Run with:
    streamlit run app.py
"""

import streamlit as st
import pickle
import pandas as pd
import requests
import os

# ── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f0f0f; }
    .stApp { background-color: #141414; color: white; }

    h1 { color: #E50914; font-size: 2.8rem; text-align: center; }
    h3 { color: #ffffff; text-align: center; font-size: 0.95rem; }

    .movie-card {
        background: #1f1f1f;
        border-radius: 12px;
        padding: 10px;
        text-align: center;
        transition: transform 0.2s;
        height: 100%;
    }
    .movie-card:hover { transform: scale(1.03); }
    .movie-title {
        color: #ffffff;
        font-size: 0.88rem;
        font-weight: 600;
        margin-top: 8px;
        line-height: 1.3;
    }
    .similarity-badge {
        background: #E50914;
        color: white;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 0.75rem;
        font-weight: bold;
        display: inline-block;
        margin-top: 5px;
    }
    div[data-testid="stSelectbox"] > div {
        background-color: #1f1f1f;
        color: white;
        border-radius: 8px;
    }
    .stButton > button {
        background-color: #E50914;
        color: white;
        font-weight: bold;
        border: none;
        border-radius: 8px;
        padding: 10px 30px;
        font-size: 1rem;
        width: 100%;
    }
    .stButton > button:hover { background-color: #b20710; }

    .info-box {
        background: #1f1f1f;
        border-left: 4px solid #E50914;
        border-radius: 6px;
        padding: 12px 16px;
        margin: 8px 0;
        color: #cccccc;
        font-size: 0.88rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Load Artifacts ───────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    if not os.path.exists("artifacts/movies.pkl"):
        st.error("❌ artifacts/movies.pkl not found. Please run `python preprocess.py` first.")
        st.stop()
    movies     = pickle.load(open("artifacts/movies.pkl", "rb"))
    similarity = pickle.load(open("artifacts/similarity.pkl", "rb"))
    return movies, similarity

movies, similarity = load_artifacts()


# ── TMDB Poster Fetch ────────────────────────────────────────────────────────
TMDB_API_KEY = "YOUR_TMDB_API_KEY"   # 🔑 Replace with your key from themoviedb.org
PLACEHOLDER  = "https://via.placeholder.com/300x450/1f1f1f/E50914?text=No+Poster"

@st.cache_data(show_spinner=False)
def fetch_poster(movie_id):
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}"
        response = requests.get(url, timeout=5)
        data = response.json()
        path = data.get("poster_path")
        if path:
            return f"https://image.tmdb.org/t/p/w500{path}"
    except Exception:
        pass
    return PLACEHOLDER


# ── Recommendation Logic ─────────────────────────────────────────────────────
def recommend(movie_title, n=5):
    """Return top-n similar movies with poster URLs and similarity scores."""
    idx = movies[movies["title"] == movie_title].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    scores = scores[1: n + 1]   # exclude the movie itself

    results = []
    for i, score in scores:
        row = movies.iloc[i]
        results.append({
            "title":      row["title"],
            "movie_id":   row["movie_id"],
            "similarity": round(score * 100, 1),
            "poster":     fetch_poster(row["movie_id"])
        })
    return results


# ── UI ───────────────────────────────────────────────────────────────────────
st.markdown("<h1>🎬 Movie Recommender</h1>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color:#888; font-size:1rem;'>"
    "Select a movie you like — we'll find 5 similar ones for you."
    "</p>",
    unsafe_allow_html=True
)
st.markdown("---")

col_sel, col_btn = st.columns([3, 1])

with col_sel:
    selected_movie = st.selectbox(
        "🔍 Search or select a movie",
        options=sorted(movies["title"].values),
        index=0
    )

with col_btn:
    st.markdown("<br>", unsafe_allow_html=True)
    search = st.button("Get Recommendations →")

# ── Show selected movie info ─────────────────────────────────────────────────
if selected_movie:
    sel_row = movies[movies["title"] == selected_movie].iloc[0]
    sel_poster = fetch_poster(sel_row["movie_id"])

    st.markdown("### 🎥 Selected Movie")
    c1, c2 = st.columns([1, 5])
    with c1:
        st.image(sel_poster, width=120)
    with c2:
        st.markdown(f"<div class='info-box'><b>{selected_movie}</b><br>Movie ID: {sel_row['movie_id']}</div>", unsafe_allow_html=True)

# ── Recommendations ──────────────────────────────────────────────────────────
if search:
    st.markdown("---")
    st.markdown("### 🍿 Top 5 Recommendations")

    with st.spinner("Finding similar movies..."):
        recs = recommend(selected_movie)

    cols = st.columns(5)
    for col, rec in zip(cols, recs):
        with col:
            st.markdown(f"""
            <div class='movie-card'>
                <img src='{rec["poster"]}' style='width:100%; border-radius:8px;'>
                <div class='movie-title'>{rec["title"]}</div>
                <div class='similarity-badge'>Match: {rec["similarity"]}%</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; color:#555; font-size:0.8rem;'>"
        "Built with Python · Scikit-learn · Streamlit · TMDB API &nbsp;|&nbsp; "
        "Charchit Jain · B.Tech AI &amp; DS · Poornima University"
        "</p>",
        unsafe_allow_html=True
    )
