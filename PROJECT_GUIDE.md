# VibeSpace — Simple Presentation & Viva Guide (Group LG 13)

This guide explains **VibeSpace** in simple, clear English for your college Mathematics presentation and viva.

---

## 1. Two-Minute Project Pitch

> "Our project **VibeSpace** is a Movie and Song Vibe Recommender built using **Linear Algebra** and **Python/NumPy**. Instead of using a black-box AI model, we represent every movie, song, and user mood as a **4-dimensional vector** in $\mathbb{R}^4$: `[Happiness, Energy, Emotion, Relaxation]`. When a user picks their mood using sliders or presets, NumPy normalizes all vectors and performs a single **matrix-vector multiplication** to compute **cosine similarity** across all 52 movies and 52 songs at once, ranking the closest matches in real time."

---

## 2. How Each Syllabus Topic Connects to VibeSpace

| Topic | Simple Meaning | How We Used It |
|---|---|---|
| **Scalars** | A single number | Each mood rating (`0`–`10`) and scaling factor $k$ |
| **Vectors** | Ordered list of numbers | User mood $\mathbf{U}$ and item mood $\mathbf{V}$ in $\mathbb{R}^4$ |
| **NumPy Representation** | Efficient arrays for math | `U` has shape `(4,)`; Movies matrix `M` has shape `(52, 4)` |
| **Linear Independence** | No vector is a combo of others | Tested live via `np.linalg.matrix_rank()` |
| **Basis** | Minimum independent set that spans a space | Standard basis $\mathbf{e}_1 \dots \mathbf{e}_4$ & dataset row-space basis |
| **Dimension** | Number of coordinates / basis vectors | Ambient mood space has dimension `4` ($\mathbb{R}^4$) |
| **Matrix Operations** | Arithmetic on grids of numbers | Transpose, addition, subtraction, `M @ U`, `M_norm @ U_norm`, heatmaps |
| **Determinants** | Scalar test for square matrices | Computed on `2×2` warm-up & user-chosen `4×4` square matrices |

---

## 3. Important Viva Questions & Answers

### Q1. Why did you choose Cosine Similarity instead of Euclidean Distance?
**Answer:** Cosine similarity measures the **angle ($\theta$)** between two vectors, focusing on the **balance/direction** of moods rather than raw intensity. If one user rates `[4, 2, 0, 2]` and a movie is `[8, 4, 0, 4]`, their mood balance is identical — cosine similarity is **1.0 (100%)**, whereas Euclidean distance penalizes them for having different magnitudes. We also provide a live side-by-side comparison chart in the Discover page.

### Q2. What happens if the user vector is `[0, 0, 0, 0]`?
**Answer:** The magnitude of `[0, 0, 0, 0]` is `0`. Cosine similarity divides by $\|\mathbf{U}\| \cdot \|\mathbf{V}\|$, causing **division by zero** (undefined angle). VibeSpace validates the input and displays a clear warning asking the user to raise at least one slider above zero.

### Q3. What is the difference between Ambient Dimension and Matrix Rank?
**Answer:** Every item has 4 mood features, so the **ambient feature space $\mathbb{R}^4$ always has dimension 4**, even though there are 52 movies and 52 songs. The **matrix rank** is the maximum number of linearly independent rows in a specific matrix (the dimension of its row space/span). For a small subset of items, rank can be less than 4; for our full datasets, `rank = 4`.

### Q4. Can 5 mood vectors in $\mathbb{R}^4$ be linearly independent?
**Answer:** **No.** In an $n$-dimensional vector space, at most $n$ vectors can be linearly independent. Because our mood space is $\mathbb{R}^4$, any set of 5 or more movies/songs is **guaranteed to be linearly dependent**.

### Q5. Why don't you calculate the determinant of the full `52 × 4` movies matrix?
**Answer:** Determinants are **only defined for square matrices ($n \times n$)**. Because `52 × 4` is rectangular, its determinant does not exist. In our Math Lab, users select **exactly 4 items** to form a `4 × 4` square matrix, and we compute its determinant to test invertibility and linear independence — not to rank recommendations directly.

### Q6. What does a determinant of zero mean?
**Answer:** It means the square matrix is **singular (non-invertible)** and its rows (and columns) are **linearly dependent**. In floating-point computing, we check both `abs(det) <= tolerance` and `matrix_rank < n` instead of exact `det == 0`.

### Q7. How does matrix-vector multiplication speed up recommendations?
**Answer:** Instead of writing a Python loop over 104 items, NumPy normalizes all rows into `M_norm` (`104 × 4`) and multiplies by unit user vector `U_norm` (`4,`). The single operation `M_norm @ U_norm` computes **all 104 cosine similarities simultaneously** in vectorized C code.

### Q8. What is the Standard Basis of $\mathbb{R}^4$?
**Answer:**
- $\mathbf{e}_1 = [1, 0, 0, 0]$ (pure Happiness)
- $\mathbf{e}_2 = [0, 1, 0, 0]$ (pure Energy)
- $\mathbf{e}_3 = [0, 0, 1, 0]$ (pure Emotion)
- $\mathbf{e}_4 = [0, 0, 0, 1]$ (pure Relaxation)

Any user mood vector $\mathbf{U} = [h, en, em, r]$ is the linear combination $h\mathbf{e}_1 + en\mathbf{e}_2 + em\mathbf{e}_3 + r\mathbf{e}_4$.

### Q9. What happens when a vector is multiplied by a positive scalar (e.g., `2 × V`)?
**Answer:** Its magnitude doubles (`‖2V‖ = 2‖V‖`), its direction stays the same, and `cos(V, 2V) = 1.0`. You can demonstrate this live in **Math Lab → A. Scalars**.

### Q10. Are the movie/song mood ratings from iTunes or TMDB?
**Answer:** **No.** The 0–10 ratings are manually curated, subjective educational values stored locally in `data/movies.csv` and `data/songs.csv`. TMDB (movies) and the iTunes Search API (songs, requiring no paid subscription) are used strictly for **optional display artwork and links** after our NumPy math engine completes the ranking.

### Q11. Does this project use Machine Learning or AI?
**Answer:** **No.** It is a classical **content-based mathematical recommender** using exact Linear Algebra formulas in NumPy. That makes every recommendation 100% explainable and auditable step by step.

---

## 4. Recommended Live Demo Flow (4 Minutes)

1. **Home (30s):** Show hero branding, catalog snapshot (52 movies + 52 songs), and click a Mood Card (e.g., *Energetic*).
2. **Discover (60s):** Show live radar chart, top recommendation highlight, match explanation, toggle **Cosine vs Euclidean** comparison tab.
3. **Math Lab (90s):**
   - Walk through **Live Cosine Calculator** Steps 1–7 for the top match.
   - Show **A. Scalars** (`2×V` still gives `cos = 1.000000`).
   - Show **D. Linear Independence** with 5 vectors (guaranteed dependent!).
   - Show **G. Matrix Ops** (`A_norm @ U_norm` and heatmap).
   - Show **H. Determinants** (`4×4` square matrix).
4. **Dataset Explorer & Favorites (30s):** Show matrix rank `4/4`, CSV download, and session-based favorites.
5. **About Project (30s):** Mention Group LG 13, API attribution, and offline independence.
