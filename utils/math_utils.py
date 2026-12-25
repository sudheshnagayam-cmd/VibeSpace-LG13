"""Core Linear Algebra and mathematical utilities for VibeSpace.

All mood vectors live in R^4 with coordinates:
    [Happiness, Energy, Emotion, Relaxation]

All calculations are performed dynamically with NumPy — nothing is hardcoded.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

FEATURE_COLUMNS: List[str] = ["happiness", "energy", "emotion", "relaxation"]
FEATURE_LABELS: List[str] = ["Happiness", "Energy", "Emotion", "Relaxation"]
AMBIENT_DIMENSION: int = 4
DEFAULT_TOLERANCE: float = 1e-8

# Each preset is a documented approximation in R^4 using the four mood dimensions.
MOOD_PRESETS: Dict[str, Dict[str, object]] = {
    "Happy": {
        "vector": [9.5, 8.0, 4.5, 6.5],
        "description": "Bright, cheerful, and uplifting vibe.",
        "emoji": "😄",
        "color": "#FBBF24",
    },
    "Sad / Emotional": {
        "vector": [2.2, 3.2, 9.8, 6.2],
        "description": "Deeply moving, reflective, and poignant.",
        "emoji": "💔",
        "color": "#60A5FA",
    },
    "Energetic": {
        "vector": [7.5, 9.8, 6.0, 1.8],
        "description": "High-voltage adrenaline and fast rhythm.",
        "emoji": "⚡",
        "color": "#F97316",
    },
    "Romantic": {
        "vector": [7.8, 4.5, 9.2, 8.4],
        "description": "Warm, tender, and heartfelt connection.",
        "emoji": "💖",
        "color": "#EC4899",
    },
    "Relaxed": {
        "vector": [7.6, 3.5, 6.5, 9.6],
        "description": "Calm, mellow, and easygoing unwind.",
        "emoji": "🌿",
        "color": "#34D399",
    },
    "Motivated": {
        "vector": [7.0, 9.4, 8.2, 2.2],
        "description": "Focused determination, grit, and drive.",
        "emoji": "🔥",
        "color": "#EF4444",
    },
    "Nostalgic": {
        "vector": [6.0, 3.8, 9.2, 8.6],
        "description": "Warm memories with bittersweet reflection.",
        "emoji": "🌙",
        "color": "#A78BFA",
    },
    "Party": {
        "vector": [9.5, 9.7, 3.2, 2.0],
        "description": "Dance-floor beats and festive celebration.",
        "emoji": "🎉",
        "color": "#22D3EE",
    },
    "Peaceful": {
        "vector": [7.0, 1.8, 7.2, 9.9],
        "description": "Serene, tranquil stillness for quiet focus.",
        "emoji": "🕊️",
        "color": "#2DD4BF",
    },
    "Custom Mood": {
        "vector": [7.5, 6.5, 7.0, 6.0],
        "description": "Dial in your own exact 4D mood vector.",
        "emoji": "🎛️",
        "color": "#8B5CF6",
    },
}


def as_float_vector(values: Sequence[float]) -> np.ndarray:
    """Convert a sequence into a 1D float64 NumPy vector."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected a 1D vector, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Vector contains NaN or infinite values.")
    return arr


def as_float_matrix(values: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Convert input into a 2D float64 NumPy matrix."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Matrix contains NaN or infinite values.")
    return arr


def create_vector(
    happiness: float, energy: float, emotion: float, relaxation: float
) -> np.ndarray:
    """Create a 4D mood vector [happiness, energy, emotion, relaxation]."""
    vec = np.array([happiness, energy, emotion, relaxation], dtype=np.float64)
    if not np.all(np.isfinite(vec)):
        raise ValueError("All mood scalar values must be finite numbers.")
    return vec


def is_zero_vector(vector: Sequence[float], tol: float = DEFAULT_TOLERANCE) -> bool:
    """Check whether a vector has zero (or numerically negligible) magnitude."""
    vec = as_float_vector(vector)
    return float(np.linalg.norm(vec)) <= tol


def vector_magnitude(vector: Sequence[float]) -> float:
    """Compute the Euclidean norm (L2 magnitude) ||v|| of a vector."""
    vec = as_float_vector(vector)
    return float(np.linalg.norm(vec))


def scalar_multiply(vector: Sequence[float], scalar: float) -> np.ndarray:
    """Multiply a vector or matrix by a real scalar."""
    if not np.isfinite(scalar):
        raise ValueError("Scalar must be a finite real number.")
    arr = np.asarray(vector, dtype=np.float64)
    return arr * float(scalar)


def vector_add(u: Sequence[float], v: Sequence[float]) -> np.ndarray:
    """Add two equal-length vectors component-wise."""
    vec_u = as_float_vector(u)
    vec_v = as_float_vector(v)
    if vec_u.shape != vec_v.shape:
        raise ValueError(
            f"Incompatible vector shapes for addition: {vec_u.shape} and {vec_v.shape}."
        )
    return vec_u + vec_v


def vector_subtract(u: Sequence[float], v: Sequence[float]) -> np.ndarray:
    """Subtract vector v from vector u component-wise."""
    vec_u = as_float_vector(u)
    vec_v = as_float_vector(v)
    if vec_u.shape != vec_v.shape:
        raise ValueError(
            f"Incompatible vector shapes for subtraction: {vec_u.shape} and {vec_v.shape}."
        )
    return vec_u - vec_v


def dot_product(u: Sequence[float], v: Sequence[float]) -> float:
    """Compute the dot product u · v of two equal-length vectors."""
    vec_u = as_float_vector(u)
    vec_v = as_float_vector(v)
    if vec_u.shape != vec_v.shape:
        raise ValueError(
            f"Incompatible vector shapes for dot product: {vec_u.shape} and {vec_v.shape}."
        )
    return float(np.dot(vec_u, vec_v))


def normalize_vector(
    vector: Sequence[float], tol: float = DEFAULT_TOLERANCE
) -> np.ndarray:
    """Return the unit vector v / ||v||. Raises ValueError for a zero vector."""
    vec = as_float_vector(vector)
    norm = float(np.linalg.norm(vec))
    if norm <= tol:
        raise ValueError("Cannot normalize a zero-magnitude vector.")
    return vec / norm


def normalize_matrix_rows(
    matrix: Sequence[Sequence[float]] | np.ndarray, tol: float = DEFAULT_TOLERANCE
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize each row of a 2D matrix to unit length.

    Returns:
        normalized_matrix: Matrix with unit-norm rows (zero rows remain zero).
        norms: 1D array of original row magnitudes.
    """
    mat = as_float_matrix(matrix)
    norms = np.linalg.norm(mat, axis=1)
    safe_norms = np.where(norms > tol, norms, 1.0)
    normalized = np.where((norms > tol)[:, np.newaxis], mat / safe_norms[:, np.newaxis], 0.0)
    return normalized, norms


def cosine_similarity_pair(
    u: Sequence[float], v: Sequence[float], tol: float = DEFAULT_TOLERANCE
) -> float:
    """Calculate cosine similarity between two nonzero vectors."""
    vec_u = as_float_vector(u)
    vec_v = as_float_vector(v)
    if vec_u.shape != vec_v.shape:
        raise ValueError(
            f"Incompatible shapes for cosine similarity: {vec_u.shape} and {vec_v.shape}."
        )
    norm_u = float(np.linalg.norm(vec_u))
    norm_v = float(np.linalg.norm(vec_v))
    if norm_u <= tol:
        raise ValueError("User/first vector has zero magnitude; cosine similarity is undefined.")
    if norm_v <= tol:
        raise ValueError("Item/second vector has zero magnitude; cosine similarity is undefined.")
    raw = float(np.dot(vec_u, vec_v) / (norm_u * norm_v))
    return float(np.clip(raw, -1.0, 1.0))


def cosine_similarity_matrix(
    user_vector: Sequence[float],
    item_matrix: Sequence[Sequence[float]] | np.ndarray,
    tol: float = DEFAULT_TOLERANCE,
) -> np.ndarray:
    """Vectorized cosine similarity between one user vector and all item rows.

    Uses matrix-vector multiplication on unit-normalized vectors:
        scores = M_norm @ u_norm
    """
    u = as_float_vector(user_vector)
    mat = as_float_matrix(item_matrix)
    if mat.shape[0] == 0:
        return np.array([], dtype=np.float64)
    if mat.shape[1] != u.shape[0]:
        raise ValueError(
            f"Dimension mismatch: user vector has length {u.shape[0]}, matrix has {mat.shape[1]} columns."
        )
    u_norm = normalize_vector(u, tol=tol)
    m_norm, row_norms = normalize_matrix_rows(mat, tol=tol)
    scores = m_norm @ u_norm
    # Zero rows get similarity 0.0 (flagged cleanly rather than producing NaN)
    scores = np.where(row_norms > tol, scores, 0.0)
    # Handle tiny floating-point overshoot cleanly
    if np.all(u >= -tol) and np.all(mat >= -tol):
        scores = np.clip(scores, 0.0, 1.0)
    else:
        scores = np.clip(scores, -1.0, 1.0)
    return scores


def euclidean_distance_pair(u: Sequence[float], v: Sequence[float]) -> float:
    """Calculate Euclidean (L2) distance ||u - v|| between two vectors."""
    vec_u = as_float_vector(u)
    vec_v = as_float_vector(v)
    if vec_u.shape != vec_v.shape:
        raise ValueError(
            f"Incompatible shapes for Euclidean distance: {vec_u.shape} and {vec_v.shape}."
        )
    return float(np.linalg.norm(vec_u - vec_v))


def euclidean_distance_matrix(
    user_vector: Sequence[float],
    item_matrix: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Vectorized Euclidean distances from user vector to every row in item_matrix."""
    u = as_float_vector(user_vector)
    mat = as_float_matrix(item_matrix)
    if mat.shape[0] == 0:
        return np.array([], dtype=np.float64)
    if mat.shape[1] != u.shape[0]:
        raise ValueError(
            f"Dimension mismatch: user vector has length {u.shape[0]}, matrix has {mat.shape[1]} columns."
        )
    return np.linalg.norm(mat - u, axis=1)


def matrix_rank(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    tol: Optional[float] = None,
) -> int:
    """Calculate the numerical rank of a matrix using SVD."""
    mat = as_float_matrix(matrix)
    if mat.size == 0:
        return 0
    return int(np.linalg.matrix_rank(mat, tol=tol))


def matrix_add(
    a: Sequence[Sequence[float]] | np.ndarray,
    b: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Add two matrices of identical shape."""
    ma, mb = as_float_matrix(a), as_float_matrix(b)
    if ma.shape != mb.shape:
        raise ValueError(
            f"Incompatible matrix shapes for addition: {ma.shape} vs {mb.shape}."
        )
    return ma + mb


def matrix_subtract(
    a: Sequence[Sequence[float]] | np.ndarray,
    b: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Subtract matrix B from matrix A (requires identical shape)."""
    ma, mb = as_float_matrix(a), as_float_matrix(b)
    if ma.shape != mb.shape:
        raise ValueError(
            f"Incompatible matrix shapes for subtraction: {ma.shape} vs {mb.shape}."
        )
    return ma - mb


def matrix_transpose(a: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Return the transpose A^T of a 2D matrix."""
    return as_float_matrix(a).T


def matrix_vector_multiply(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    vector: Sequence[float],
) -> np.ndarray:
    """Compute matrix-vector product M @ v with shape validation."""
    mat = as_float_matrix(matrix)
    vec = as_float_vector(vector)
    if mat.shape[1] != vec.shape[0]:
        raise ValueError(
            f"Incompatible shapes for matrix-vector multiply: {mat.shape} @ {vec.shape}."
        )
    return mat @ vec


def matrix_multiply(
    a: Sequence[Sequence[float]] | np.ndarray,
    b: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Compute matrix product A @ B with shape validation."""
    ma, mb = as_float_matrix(a), as_float_matrix(b)
    if ma.shape[1] != mb.shape[0]:
        raise ValueError(
            f"Incompatible shapes for matrix multiplication: {ma.shape} @ {mb.shape}."
        )
    return ma @ mb


def standard_basis(dim: int = AMBIENT_DIMENSION) -> np.ndarray:
    """Return the standard basis matrix I_dim whose rows are e1, e2, ..., ed."""
    if dim <= 0:
        raise ValueError("Dimension must be a positive integer.")
    return np.eye(dim, dtype=np.float64)


def check_linear_independence(
    vectors: Sequence[Sequence[float]] | np.ndarray,
    tol: float = DEFAULT_TOLERANCE,
) -> Dict[str, object]:
    """Check whether a set of vectors (rows of a matrix) is linearly independent."""
    mat = as_float_matrix(vectors)
    num_vectors, ambient_dim = mat.shape
    rank = matrix_rank(mat, tol=tol)
    is_independent = (num_vectors > 0) and (rank == num_vectors)
    if num_vectors > ambient_dim:
        reason = (
            f"Cannot be linearly independent: {num_vectors} vectors in R^{ambient_dim} "
            f"always exceed the ambient dimension ({ambient_dim})."
        )
    elif is_independent:
        reason = (
            f"Rank ({rank}) equals the number of selected vectors ({num_vectors}), "
            "so no vector is a linear combination of the others."
        )
    else:
        reason = (
            f"Rank ({rank}) is less than the number of selected vectors ({num_vectors}), "
            "so at least one vector is a linear combination of the others."
        )
    return {
        "matrix": mat,
        "num_vectors": num_vectors,
        "ambient_dim": ambient_dim,
        "rank": rank,
        "is_independent": is_independent,
        "tolerance": tol,
        "explanation": reason,
    }


def find_row_space_basis(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    labels: Optional[Sequence[str]] = None,
    tol: float = DEFAULT_TOLERANCE,
) -> Dict[str, object]:
    """Select linearly independent rows forming a basis for the row space of matrix."""
    mat = as_float_matrix(matrix)
    target_rank = matrix_rank(mat, tol=tol)
    selected_indices: List[int] = []
    basis_rows: List[np.ndarray] = []

    current_rank = 0
    for idx in range(mat.shape[0]):
        candidate_rows = basis_rows + [mat[idx]]
        candidate_mat = np.vstack(candidate_rows)
        new_rank = matrix_rank(candidate_mat, tol=tol)
        if new_rank > current_rank:
            selected_indices.append(idx)
            basis_rows.append(mat[idx])
            current_rank = new_rank
            if current_rank == target_rank:
                break

    basis_matrix = (
        np.vstack(basis_rows)
        if basis_rows
        else np.empty((0, mat.shape[1]), dtype=np.float64)
    )
    selected_labels = (
        [labels[i] for i in selected_indices]
        if labels is not None
        else [f"Row {i}" for i in selected_indices]
    )
    verified_rank = matrix_rank(basis_matrix, tol=tol) if basis_rows else 0
    return {
        "indices": selected_indices,
        "labels": selected_labels,
        "basis_matrix": basis_matrix,
        "target_rank": target_rank,
        "verified_rank": verified_rank,
        "is_valid_basis": verified_rank == target_rank == len(selected_indices),
    }


def compute_determinant_info(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    tol: float = 1e-6,
) -> Dict[str, object]:
    """Compute determinant, rank, and singularity analysis for a square matrix."""
    mat = as_float_matrix(matrix)
    if mat.shape[0] != mat.shape[1]:
        raise ValueError(
            f"Determinant is only defined for square matrices, got shape {mat.shape}."
        )
    n = mat.shape[0]
    det = float(np.linalg.det(mat))
    rank = matrix_rank(mat)
    is_singular = (abs(det) <= tol) or (rank < n)
    return {
        "matrix": mat,
        "shape": mat.shape,
        "determinant": det,
        "rank": rank,
        "is_singular": is_singular,
        "is_invertible": not is_singular,
        "is_independent": not is_singular,
        "tolerance": tol,
    }


def step_by_step_cosine(
    user_vector: Sequence[float],
    item_vector: Sequence[float],
    feature_labels: Sequence[str] = FEATURE_LABELS,
) -> Dict[str, object]:
    """Produce a complete step-by-step cosine similarity & Euclidean calculation."""
    u = as_float_vector(user_vector)
    v = as_float_vector(item_vector)
    if u.shape != v.shape:
        raise ValueError("User vector and item vector must have the same length.")
    products = u * v
    dot = float(np.sum(products))
    norm_u = float(np.linalg.norm(u))
    norm_v = float(np.linalg.norm(v))
    if norm_u <= DEFAULT_TOLERANCE or norm_v <= DEFAULT_TOLERANCE:
        raise ValueError("Both vectors must be nonzero to compute cosine similarity.")
    u_unit = u / norm_u
    v_unit = v / norm_v
    cos_sim = float(np.clip(dot / (norm_u * norm_v), -1.0, 1.0))
    angle_deg = float(np.degrees(np.arccos(cos_sim)))
    euc_dist = float(np.linalg.norm(u - v))
    match_pct = float(np.clip(cos_sim, 0.0, 1.0) * 100.0)
    explanation = explain_match(u, v, feature_labels=feature_labels)
    return {
        "user_vector": u,
        "item_vector": v,
        "products": products,
        "dot_product": dot,
        "norm_user": norm_u,
        "norm_item": norm_v,
        "denominator": norm_u * norm_v,
        "user_normalized": u_unit,
        "item_normalized": v_unit,
        "cosine_similarity": cos_sim,
        "similarity_percent": match_pct,
        "angle_degrees": angle_deg,
        "euclidean_distance": euc_dist,
        "explanation": explanation,
    }


def explain_match(
    user_vector: Sequence[float],
    item_vector: Sequence[float],
    feature_labels: Sequence[str] = FEATURE_LABELS,
) -> Dict[str, object]:
    """Generate a factual, numerical explanation of how two vectors compare."""
    u = as_float_vector(user_vector)
    v = as_float_vector(item_vector)
    if is_zero_vector(u) or is_zero_vector(v):
        return {
            "summary": "Cannot compare because at least one vector has zero magnitude.",
            "closest_features": [],
            "largest_gap_feature": None,
            "norm_diffs": {},
            "raw_diffs": {},
        }
    u_norm = normalize_vector(u)
    v_norm = normalize_vector(v)
    norm_diffs = np.abs(u_norm - v_norm)
    raw_diffs = np.abs(u - v)
    order = np.argsort(norm_diffs)
    closest = [feature_labels[int(i)] for i in order[:2]]
    gap_idx = int(order[-1])
    gap_label = feature_labels[gap_idx]

    if norm_diffs[gap_idx] < 0.12:
        summary = (
            f"Balanced alignment across all four normalized dimensions, "
            f"closest on {closest[0]} and {closest[1]}."
        )
    else:
        direction = "higher" if v_norm[gap_idx] > u_norm[gap_idx] else "lower"
        summary = (
            f"Strongest directional match on {closest[0]} and {closest[1]}; "
            f"relative {gap_label} share is slightly {direction} (Δ={norm_diffs[gap_idx]:.2f})."
        )
    return {
        "summary": summary,
        "closest_features": closest,
        "largest_gap_feature": gap_label,
        "norm_diffs": {
            feature_labels[i]: float(norm_diffs[i]) for i in range(len(feature_labels))
        },
        "raw_diffs": {
            feature_labels[i]: float(raw_diffs[i]) for i in range(len(feature_labels))
        },
    }


def get_mood_tags(item_vector: Sequence[float]) -> List[str]:
    """Derive concise descriptive tags from curated scalar ratings (0–10)."""
    h, en, em, rx = as_float_vector(item_vector)
    tags: List[str] = []
    if h >= 8.0:
        tags.append("Upbeat")
    elif h <= 3.5:
        tags.append("Melancholic")
    if en >= 8.5:
        tags.append("High Energy")
    elif en <= 3.8:
        tags.append("Mellow")
    if em >= 8.5:
        tags.append("Deeply Emotional")
    if rx >= 8.0:
        tags.append("Relaxing")
    if not tags:
        # Pick dominant feature when ratings are moderate
        idx = int(np.argmax([h, en, em, rx]))
        fallback_labels = ["Balanced Joy", "Steady Drive", "Expressive", "Easygoing"]
        tags.append(fallback_labels[idx])
    return tags[:3]
