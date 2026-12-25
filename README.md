# VibeSpace — Movie/Song Vibe Recommender

## Live Application

**Live Demo:** [Launch VibeSpace](https://vibespacelg13.streamlit.app/)

**GitHub Repository:** [View Source Code](https://github.com/sudheshnagayam-cmd/VibeSpace-LG13)

The application is deployed on Streamlit Community Cloud
and can be accessed directly through a web browser.

## Academic Project Details

- **University:** Aurora University
- **Subject:** Mathematics — Linear Algebra
- **Group:** LG 13
- **Project Title:** Movie/Song Vibe Recommender
- **Application Name:** VibeSpace

### Project Team

| S.No. | Student Name | Roll Number |
|-------|--------------|-------------|
| 1 | Jaswanth Kumar | 9026 |
| 2 | Sudeshna | 9039 |
| 3 | Jaydeep Mallick | 9047 |
| 4 | Bhargava Sai | 9055 |
| 5 | Rithwik Reddy | 9059 |

---

## Project Overview

VibeSpace is an interactive, mood-based movie and song recommendation
web application developed using Python, Streamlit and NumPy.

The project demonstrates the practical application of Linear Algebra
in recommendation systems. Instead of relying on black-box AI models,
VibeSpace uses mathematical concepts such as vectors, matrices,
normalization, dot products and cosine similarity to generate
transparent recommendations.

Every movie, song and user mood preference is represented as a
four-dimensional vector in ℝ⁴.

$$
\mathbf{U} = [\text{Happiness}, \text{Energy},
\text{Emotion}, \text{Relaxation}]
$$

Each mood feature is assigned a value between 0 and 10.

---

## Project Objectives

- Apply Linear Algebra concepts to a real-world recommendation system.
- Represent movies, songs and user preferences as numerical vectors.
- Calculate similarity using NumPy matrix operations.
- Compare cosine similarity and Euclidean distance.
- Demonstrate mathematical computations through interactive visualizations.
- Provide personalized mood-based recommendations across multiple languages.

---

## Key Features

### Home Page

- Dark-themed interactive interface.
- Live catalog statistics.
- Mood preset selection cards.
- Featured movies and songs.
- Overview of the recommendation workflow.
- Linear Algebra concepts overview.

### Discover Vibe

- Ten mood presets.
- Four adjustable mood sliders.
- Surprise Me and Reset controls.
- Movie and song category filters.
- Language and genre filters.
- Adjustable number of recommendations.
- Cosine similarity ranking.
- Euclidean distance comparison.
- Interactive radar and bar charts.
- Numerical explanations for recommendations.
- Movie posters and song album artwork.

### Mathematics Lab

Interactive calculations covering:

1. Scalars and scalar multiplication.
2. Vectors and vector operations.
3. NumPy array representation.
4. Linear independence and matrix rank.
5. Standard basis and row-space basis.
6. Dimension and vector spaces.
7. Matrix operations.
8. Determinants of square matrices.
9. Cosine similarity.
10. Euclidean distance and vector normalization.

The Math Lab includes a seven-step cosine similarity calculator
with dynamic mathematical equations and interactive charts.

### Dataset Explorer

- Browse and search the curated datasets.
- Filter movies and songs by language, genre and mood.
- Inspect numerical mood vectors.
- View matrix shape and matrix rank.
- Analyze summary statistics.
- Visualize mood, language and genre distributions.
- Download filtered datasets as CSV files.

### My Favorites

- Save and remove recommended movies and songs.
- Filter saved items by category.
- Calculate the average mood vector of saved items.
- Generate recommendations from favorite items.
- No user registration or database required.

Favorites are stored in Streamlit session state and may reset
when a new browser session starts.

### About Project

- Aurora University and Group LG 13 details.
- Project team information.
- Project objectives.
- Recommendation workflow.
- System architecture.
- Mathematical concepts and technologies.
- Applications, limitations and future scope.
- API credits and attribution.

---

## Dataset Information

| Dataset | Number of Items | Matrix Shape | Matrix Rank |
|---------|-----------------|--------------|-------------|
| Movies | 52 | 52 × 4 | 4 |
| Songs | 52 | 52 × 4 | 4 |
| Total | 104 | 104 × 4 | 4 |

The datasets include movies and songs across four languages:

- Telugu
- Hindi
- Tamil
- English

The four numerical features are:

| Feature | Description | Range |
|---------|-------------|-------|
| Happiness | Cheerfulness and positivity | 0–10 |
| Energy | Intensity and excitement | 0–10 |
| Emotion | Emotional depth | 0–10 |
| Relaxation | Calmness and peacefulness | 0–10 |

All mood ratings are manually curated subjective educational
values. They are not scientifically measured emotional attributes
or data retrieved from external APIs.

---

## Mathematical Workflow

```text
User Mood Selection
        ↓
Four-Dimensional User Vector U
        ↓
Curated Dataset Feature Matrix M
        ↓
Vector Normalization
        ↓
Matrix-Vector Multiplication
        ↓
Cosine Similarity Calculation
        ↓
Ranking and Top-N Selection
        ↓
External Artwork Retrieval
  Movies: TMDB → OMDb → SVG Fallback
  Songs: iTunes → SVG Fallback
        ↓
Personalized Recommendations
        ↓
Interactive Mathematical Explanations
```

---

## Mathematical Formulas

### Vector Magnitude

$$
\|\mathbf{v}\| =
\sqrt{v_1^2 + v_2^2 + v_3^2 + v_4^2}
$$

### Dot Product

$$
\mathbf{U}\cdot\mathbf{V}
= \sum_{i=1}^{4}u_iv_i
$$

### Unit Vector Normalization

$$
\hat{\mathbf{v}} =
\frac{\mathbf{v}}{\|\mathbf{v}\|}
$$

Normalization is undefined for a zero vector.

### Cosine Similarity

$$
\cos(\theta)=
\frac{\mathbf{U}\cdot\mathbf{V}}
{\|\mathbf{U}\|\|\mathbf{V}\|}
$$

### Vibe Match Percentage

$$
\text{Vibe Match} = \cos(\theta)\times100
$$

The Vibe Match percentage represents mathematical similarity,
not a probability or guarantee of user satisfaction.

### Euclidean Distance

$$
d(\mathbf{U},\mathbf{V}) =
\sqrt{\sum_{i=1}^{4}(u_i-v_i)^2}
$$

### Matrix-Vector Scoring

$$
\text{scores} =
M_{\text{norm}}\hat{\mathbf{U}}
$$

### Linear Independence

For a matrix containing k selected vectors as rows,
the vectors are linearly independent when:

$$
\text{rank}(A)=k
$$

Because the mood vectors belong to ℝ⁴, at most four
vectors can be linearly independent.

### Determinant

For a 2 × 2 square matrix:

$$
A =
\begin{bmatrix}
a & b\\
c & d
\end{bmatrix}
$$

$$
\det(A)=ad-bc
$$

A square matrix is invertible when its determinant is nonzero.

Determinants are used in the Math Lab to demonstrate
invertibility and linear independence, not to rank
recommendations directly.

---

## Technology Stack

| Technology | Purpose |
|------------|---------|
| Python 3.11 | Core programming language |
| Streamlit | Interactive web application |
| NumPy | Linear Algebra and vectorized computations |
| Pandas | Dataset processing and filtering |
| Plotly | Interactive charts and visualizations |
| Requests | External API communication |
| python-dotenv | Environment configuration |
| Pytest | Automated testing |
| HTML and CSS | Custom interface styling |
| TMDB API | Primary movie metadata provider |
| OMDb API | Alternative movie poster provider |
| iTunes Search API | Song album artwork and store links |

---

## External API Integration

### TMDB API

TMDB is the primary movie metadata provider when
credentials are configured and the service is reachable.

### OMDb API

OMDb is used as an alternative movie metadata and poster
provider when TMDB artwork is unavailable.

This helps the application continue displaying movie posters
during TMDB network connectivity issues.

### iTunes Search API

The iTunes Search API provides song album artwork and official
store links without requiring a song artwork API key.

### Offline Fallback

Original SVG placeholders are displayed when external artwork
cannot be retrieved.

All mathematical recommendations use local datasets and do
not depend on the external APIs.

A legacy Spotify service is retained for compatibility with
earlier tests but is not used by the active interface.

---

## Project Structure

```text
Movie-Song-Vibe-Recommender/
├── app.py
├── data/
│   ├── movies.csv
│   └── songs.csv
├── services/
│   ├── recommendation_service.py
│   ├── tmdb_service.py
│   ├── omdb_service.py
│   ├── itunes_service.py
│   └── spotify_service.py
├── utils/
│   ├── math_utils.py
│   ├── data_loader.py
│   ├── validators.py
│   └── visualization_utils.py
├── components/
│   ├── theme.py
│   ├── navigation.py
│   └── cards.py
├── views/
│   ├── home.py
│   ├── discover.py
│   ├── math_lab.py
│   ├── dataset_explorer.py
│   ├── favorites.py
│   └── about.py
├── assets/
│   ├── styles.css
│   ├── logo.svg
│   ├── fallback_movie.svg
│   ├── fallback_song.svg
│   └── additional_original_assets/
│       └── hero_vectors.svg
├── tests/
│   ├── test_math_utils.py
│   ├── test_recommendations.py
│   ├── test_dataset.py
│   └── test_api_services.py
├── .streamlit/
│   └── config.toml
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── PROJECT_GUIDE.md
```

---

## Installation and Setup

### 1. Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
```

macOS / Linux:

```bash
python3 -m venv .venv
```

### 2. Activate the Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Optional API Credentials

If a `.env` file does not already exist, create one in the
project root using `.env.example` as a template.

```env
TMDB_ACCESS_TOKEN=your_tmdb_access_token
OMDB_API_KEY=your_omdb_api_key

# Legacy Spotify configuration (optional)
SPOTIFY_CLIENT_ID=
SPOTIFY_CLIENT_SECRET=
```

TMDB and OMDb credentials are optional for mathematical
functionality. The recommendation engine works without them,
using SVG placeholders when movie artwork is unavailable.

Never share or commit actual API credentials.

### 5. Run the Application

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Alternatively, after activating the virtual environment:

```bash
streamlit run app.py
```

The default local URL is:

```text
http://127.0.0.1:8501
```

If the default port is occupied, Streamlit may select another
available port. Open the URL displayed in the terminal.

---

## Automated Testing

Run the test suite using:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Alternatively:

```bash
pytest -v
```

The test suite covers mathematical calculations, recommendation
ranking, dataset validation and API service behavior.

### Verified Test Result

```text
33 passed in 3.43s
```

This result was recorded after integrating OMDb.
Rerun the test suite after subsequent code changes.

---

## Deployment

The application can be prepared for deployment through
Streamlit Community Cloud.

1. Upload the project to a GitHub repository.
2. Ensure API credentials and virtual environment files are excluded.
3. Connect the repository to Streamlit Community Cloud.
4. Select `app.py` as the application entry point.
5. Configure the optional API credentials through deployment secrets.

Example secrets configuration:

```toml
TMDB_ACCESS_TOKEN = "your_tmdb_access_token"
OMDB_API_KEY = "your_omdb_api_key"
```

The local server configuration binds to `127.0.0.1`.
This address setting may need to be removed or overridden
for cloud deployment.

---

## Security

- API credentials are managed through environment configuration.
- Real API credentials must not be included in GitHub commits.
- Local testing uses localhost binding.
- CORS and XSRF protection are enabled in the local configuration.
- Favorites use session state without requiring personal accounts.

Files that must remain private or excluded from version control:

- `.env`
- `.streamlit/secrets.toml`
- `.venv/`
- Python cache files

---

## Real-World Applications

- Movie and music recommendation systems.
- Content-based filtering.
- Document similarity and information retrieval.
- Search relevance ranking.
- E-commerce product recommendations.
- Educational mathematical visualizations.

---

## Limitations

- Mood scores are subjective educational ratings.
- Four-dimensional vectors simplify complex human emotions.
- The catalog contains a limited number of movies and songs.
- External artwork depends on API and network availability.
- Favorites are session-based rather than permanently stored.
- Similarity scores do not guarantee user satisfaction.

---

## Future Scope

- Expand the movie and song datasets.
- Support additional languages and genres.
- Introduce custom feature weights.
- Add permanent user profiles and favorites.
- Explore PCA and SVD for dimensionality reduction.
- Improve metadata matching accuracy.

---

## Troubleshooting

### Movie Posters Are Not Loading

Check whether the TMDB and OMDb credentials are configured
correctly and whether the APIs are reachable.

The application attempts OMDb when TMDB artwork is unavailable.
If both services are unavailable, original SVG placeholders
are displayed.

### Song Covers Are Not Loading

Check the internet connection and iTunes API availability.
Use the Retry Artwork button to refresh the iTunes cache.

### Zero Vector Warning

Set at least one mood slider above zero because cosine
similarity requires a nonzero vector magnitude.

### Favorites Are Missing

Favorites are stored in Streamlit session state.
They may reset when a new browser session starts.

---

## API Credits and Attribution

### TMDB

This product uses the TMDB API but is not endorsed or
certified by TMDB.

Website: https://www.themoviedb.org/

### OMDb

Movie metadata and poster URLs are provided through the OMDb API
when used as the fallback provider.

Website: https://www.omdbapi.com/

### iTunes

Song album artwork and official store links are provided
courtesy of the iTunes Search API.

No copyrighted songs are downloaded or played by VibeSpace.
External API information does not determine the mathematical
recommendation scores.

Movie posters and album artwork belong to their respective
rights holders.

---

## Academic Purpose

VibeSpace is a non-commercial educational project developed
by Group LG 13, Aurora University, to demonstrate the
real-world application of Linear Algebra in recommendation systems.

**Developed by Group LG 13 — Aurora University.**