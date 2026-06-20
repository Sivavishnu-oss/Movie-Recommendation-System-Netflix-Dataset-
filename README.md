# 🎬 Movie Recommendation System

A movie/TV-show recommendation system built on the Netflix titles dataset,
combining **content-based filtering** and **collaborative filtering** with
machine learning models from scikit-learn.

## What's inside

| File | Description |
|---|---|
| `movie_recommendation_system.ipynb` | Complete, pre-run Jupyter notebook with all code, explanations, charts, and results |
| `netflix_data.csv` | Input dataset (Netflix titles metadata) |
| `outputs/` | Saved trained models and exported charts (generated when you run the notebook) |

## Dataset

`netflix_data.csv` contains metadata for ~8,800 Netflix movies and TV shows:
`title`, `director`, `cast`, `country`, `release_year`, `rating`,
`duration`, `listed_in` (genres), `description`, etc.

**Important:** this dataset has **no real user ratings or interaction
history** — it's pure content metadata. This affects the two approaches
differently (see below).

## Approach

### 1. Content-Based Filtering (real data)
- Combines each title's genres, director, top cast members, and
  description into a single text "soup".
- Vectorizes the soup with **TF-IDF** (`sklearn.feature_extraction.text.TfidfVectorizer`).
- Uses a **Nearest Neighbors** model (`sklearn.neighbors.NearestNeighbors`,
  cosine distance) to find the most similar titles to any given title.
- Includes a simple genre-based fallback recommender for cold-start users.

### 2. Collaborative Filtering (synthetic demo data)
Since the dataset has no real user–item ratings, true collaborative
filtering can't be trained on it directly. To demonstrate the technique
properly, the notebook **simulates a panel of 400 synthetic users**, each
with 1–2 favorite genres, rating a random sample of titles (favorite-genre
titles rated higher, with noise). This produces a realistic, learnable
ratings matrix.

- Builds a user–item ratings matrix from the synthetic ratings.
- Trains a **matrix factorization** model using **Truncated SVD**
  (`sklearn.decomposition.TruncatedSVD`) on mean-centered ratings.
- Evaluates with **RMSE** on a held-out test split, compared against
  global-mean and user-mean baselines.
- Provides a `recommend_for_user(user_id, n)` function returning top-N
  predicted titles for a user.

> To use this in production, replace the synthetic ratings block with your
> real ratings / likes / watch-history table — everything downstream
> (training, evaluation, recommend function) works unchanged.

### 3. Hybrid Recommender (bonus)
Combines both: takes a user's top collaborative-filtering picks, then
expands each one with content-based "more like this" recommendations —
similar to a "Because you watched..." row.

## Setup

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

Or with a requirements file:

```bash
pip install -r requirements.txt
```

`requirements.txt`:
```
pandas
numpy
scikit-learn
matplotlib
seaborn
jupyter
```

## Running

1. Place `netflix_data.csv` in the same folder as the notebook.
2. Launch Jupyter and open the notebook:
   ```bash
   jupyter notebook movie_recommendation_system.ipynb
   ```
3. Run all cells (`Kernel > Restart & Run All`). The notebook will:
   - Clean and explore the data
   - Train the content-based model
   - Generate synthetic ratings and train the collaborative filtering model
   - Print evaluation metrics and example recommendations
   - Save trained models and charts to `outputs/`

## Example usage (from the notebook)

```python
# Content-based: "more like this"
recommend_content('Stranger Things', n=8)

# Genre-based fallback
recommend_by_genre('Romantic', n=8)

# Collaborative filtering: personalized picks for a user
recommend_for_user(user_id=7, n=8)

# Hybrid: CF picks expanded with content-based similar titles
hybrid_recommend(user_id=7, n=10)
```

## Results summary

- Content-based recommendations were spot-checked against known titles
  (e.g. *Stranger Things*, *The Conjuring*) and correctly surface
  same-genre, tonally-similar titles.
- The collaborative filtering SVD model achieved a lower RMSE than both
  the global-mean and user-mean baselines on held-out synthetic test
  ratings, confirming the matrix factorization is learning real signal
  from the simulated genre-preference patterns.

## Limitations & next steps

- Collaborative filtering is demonstrated on **simulated** ratings, not
  real user behavior — treat its accuracy numbers as a methodology
  demonstration, not a production benchmark.
- Content similarity is based only on metadata in the CSV (no
  audio/video/trailer features, no real popularity signal).
- Next steps for a production system: plug in real interaction data
  (ratings, watch time, clicks), try neural collaborative filtering or
  two-tower embedding models, and A/B test hybrid weighting between
  content and collaborative scores.

## Tech stack

`pandas` · `numpy` · `scikit-learn` (`TfidfVectorizer`, `NearestNeighbors`,
`TruncatedSVD`) · `matplotlib` · `seaborn`
