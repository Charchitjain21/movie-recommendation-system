# 🎬 Movie Recommendation System

> A content-based movie recommender built with Python, Scikit-learn, and Streamlit.
> Enter any movie title → get 5 similar movies with posters instantly.

---

## 📌 Project Overview

| Field | Detail |
|---|---|
| **Type** | Content-Based Filtering |
| **Dataset** | TMDB 5000 Movies (Kaggle) |
| **Algorithm** | Cosine Similarity on Bag-of-Words vectors |
| **Interface** | Streamlit Web App |
| **API** | TMDB API (movie posters) |
| **Author** | Charchit Jain — B.Tech AI & DS, Poornima University |

---

## 🗂️ Project Structure

```
movie_recommender/
│
├── app.py               ← Streamlit web application (main UI)
├── preprocess.py        ← Data preprocessing & model building (run once)
├── requirements.txt     ← Python dependencies
├── README.md            ← This file
│
├── data/                ← Place Kaggle CSV files here
│   ├── tmdb_5000_movies.csv
│   └── tmdb_5000_credits.csv
│
└── artifacts/           ← Auto-generated after running preprocess.py
    ├── movies.pkl
    └── similarity.pkl
```

---

## ⚙️ How It Works

### Step 1 — Data Preprocessing
- Load `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv`
- Extract: **genres**, **keywords**, **top 3 cast**, **director**, **overview**
- Merge all extracted fields into a single `tags` string per movie

### Step 2 — Vectorization
- Apply **CountVectorizer** (max 5000 features, English stop words removed)
- Convert all movie tags into numerical vectors → **Bag of Words model**
- Apply **Porter Stemmer** to normalize word forms (e.g., "loving" → "love")

### Step 3 — Similarity Matrix
- Compute **Cosine Similarity** between all movie vectors
- Result: a **4800 × 4800** similarity matrix

### Step 4 — Recommendation
- User selects a movie → fetch its row from the similarity matrix
- Sort scores in descending order → return **Top 5 matches**

### Step 5 — UI & Posters
- **Streamlit** renders the interactive web interface
- **TMDB API** fetches poster images for each recommended movie

---

## 🚀 Setup & Run

### 1. Clone / Download the project
```bash
cd movie_recommender
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download Dataset from Kaggle
Go to → https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata

Download both files and place them inside a `data/` folder:
```
data/tmdb_5000_movies.csv
data/tmdb_5000_credits.csv
```

### 4. Get your TMDB API Key (Free)
1. Go to → https://www.themoviedb.org/
2. Create a free account
3. Go to **Settings → API → Create API Key**
4. Copy the key and paste it in `app.py`:
```python
TMDB_API_KEY = "paste_your_key_here"
```

### 5. Run Preprocessing (one time only)
```bash
python preprocess.py
```
This creates `artifacts/movies.pkl` and `artifacts/similarity.pkl`

### 6. Launch the App
```bash
streamlit run app.py
```
Open in browser → `http://localhost:8501`

---

## 📸 App Preview

```
┌─────────────────────────────────────────────┐
│  🎬  Movie Recommender                       │
│                                             │
│  🔍 Search: [ Avatar              ▼ ]  [→]  │
│                                             │
│  🎥 Selected: Avatar                        │
│                                             │
│  🍿 Top 5 Recommendations:                 │
│  ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐ │
│  │Poster│ │Poster│ │Poster│ │Poster│ │Poster│ │
│  │ 92%  │ │ 88%  │ │ 85%  │ │ 83%  │ │ 81%  │ │
│  └──────┘ └──────┘ └──────┘ └──────┘ └──────┘ │
└─────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3 |
| Data Processing | Pandas, NumPy |
| NLP | NLTK (Porter Stemmer), CountVectorizer |
| ML Algorithm | Cosine Similarity (Scikit-learn) |
| Web App | Streamlit |
| Poster Fetch | TMDB REST API |
| Dataset | TMDB 5000 (Kaggle) |

---

## 📊 Outcome

- ✅ Content-based recommendations across **4,800+ movies**
- ✅ **Similarity score (%)** displayed for each recommendation
- ✅ **Movie posters** dynamically fetched via TMDB API
- ✅ Netflix-style dark UI with hover animations
- ✅ Complete ML pipeline: raw data → preprocessing → model → deployment

---

## 🔮 Future Enhancements

- Add **Collaborative Filtering** (user ratings based)
- Add **Hybrid Model** (content + collaborative)
- Add genre/year **filter options**
- Store user history using **session state**
- Deploy on **Streamlit Cloud** or **Hugging Face Spaces**

---

*Built by **Charchit Jain** | B.Tech AI & Data Science | Poornima University, Jaipur*
