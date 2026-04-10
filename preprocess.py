"""
preprocess.py
=============
Run this ONCE to process the TMDB dataset and generate:
  - movies.pkl   (cleaned movie dataframe)
  - similarity.pkl (cosine similarity matrix)

Usage:
    python preprocess.py
"""

import pandas as pd
import numpy as np
import ast
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.stem import PorterStemmer

nltk.download('punkt', quiet=True)

# ── 1. Load Data ────────────────────────────────────────────────────────────
print("[1/6] Loading datasets...")
movies   = pd.read_csv("data/tmdb_5000_movies.csv")
credits  = pd.read_csv("data/tmdb_5000_credits.csv")

# Merge on title
movies = movies.merge(credits, on="title")

# Keep only useful columns
movies = movies[["movie_id", "title", "overview", "genres",
                 "keywords", "cast", "crew"]]
movies.dropna(inplace=True)
print(f"    Loaded {len(movies)} movies.")

# ── 2. Helper Functions ──────────────────────────────────────────────────────
def extract_names(obj, limit=None):
    """Parse a JSON-like list and return name strings."""
    result = []
    for item in ast.literal_eval(obj):
        result.append(item["name"].replace(" ", ""))
        if limit and len(result) == limit:
            break
    return result

def get_director(obj):
    """Return director name from crew list."""
    for item in ast.literal_eval(obj):
        if item["job"] == "Director":
            return [item["name"].replace(" ", "")]
    return []

# ── 3. Feature Extraction ────────────────────────────────────────────────────
print("[2/6] Extracting features...")
movies["genres"]   = movies["genres"].apply(extract_names)
movies["keywords"] = movies["keywords"].apply(extract_names)
movies["cast"]     = movies["cast"].apply(lambda x: extract_names(x, limit=3))
movies["crew"]     = movies["crew"].apply(get_director)
movies["overview"] = movies["overview"].apply(lambda x: x.split())

# ── 4. Build Tags ────────────────────────────────────────────────────────────
print("[3/6] Building tags...")
movies["tags"] = (
    movies["overview"] +
    movies["genres"]   +
    movies["keywords"] +
    movies["cast"]     +
    movies["crew"]
)

# Final clean dataframe
df = movies[["movie_id", "title", "tags"]].copy()
df["tags"] = df["tags"].apply(lambda x: " ".join(x).lower())

# ── 5. Stemming ──────────────────────────────────────────────────────────────
print("[4/6] Stemming tokens...")
ps = PorterStemmer()

def stem(text):
    return " ".join([ps.stem(word) for word in text.split()])

df["tags"] = df["tags"].apply(stem)

# ── 6. Vectorize & Compute Similarity ───────────────────────────────────────
print("[5/6] Vectorizing with CountVectorizer (max 5000 features)...")
cv = CountVectorizer(max_features=5000, stop_words="english")
vectors = cv.fit_transform(df["tags"]).toarray()

print("[6/6] Computing cosine similarity matrix (4800×4800)... (may take ~30s)")
similarity = cosine_similarity(vectors)

# ── 7. Save Artifacts ────────────────────────────────────────────────────────
import os
os.makedirs("artifacts", exist_ok=True)
pickle.dump(df, open("artifacts/movies.pkl", "wb"))
pickle.dump(similarity, open("artifacts/similarity.pkl", "wb"))

print("\n✅ Done! Saved:")
print("   artifacts/movies.pkl")
print("   artifacts/similarity.pkl")
print("\nNow run:  streamlit run app.py")
