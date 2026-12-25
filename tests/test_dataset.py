"""Automated tests for dataset integrity and schema validation."""

import numpy as np
import pandas as pd

from utils.data_loader import get_feature_matrix, load_all_datasets
from utils.math_utils import find_row_space_basis, matrix_rank
from utils.validators import validate_dataset


def test_datasets_load_and_validate():
    bundle = load_all_datasets()
    assert bundle["movies_valid"] is True, bundle["errors"]
    assert bundle["songs_valid"] is True, bundle["errors"]
    assert len(bundle["movies"]) >= 50
    assert len(bundle["songs"]) >= 50


def test_datasets_have_diverse_languages():
    bundle = load_all_datasets()
    expected = {"Telugu", "Hindi", "Tamil", "English"}
    assert expected.issubset(set(bundle["movies"]["language"]))
    assert expected.issubset(set(bundle["songs"]["language"]))


def test_dataset_matrix_rank_and_basis_independent():
    bundle = load_all_datasets()
    for key in ("movies", "songs"):
        df = bundle[key]
        mat = get_feature_matrix(df)
        assert mat.shape == (len(df), 4)
        rk = matrix_rank(mat)
        assert rk == 4
        basis = find_row_space_basis(mat, labels=df["title"].tolist())
        assert basis["is_valid_basis"] is True
        assert matrix_rank(basis["basis_matrix"]) == rk


def test_validator_catches_invalid_ratings_and_zero_vectors():
    bad_df = pd.DataFrame(
        {
            "id": ["M1", "M1"],  # duplicate
            "title": ["Test Movie", "Zero Movie"],
            "release_year": [2022, 2023],
            "language": ["Telugu", "Hindi"],
            "genre": ["Drama", "Drama"],
            "description": ["desc", "desc"],
            "happiness": [12.0, 0.0],  # out of bounds
            "energy": [5.0, 0.0],
            "emotion": [5.0, 0.0],
            "relaxation": [5.0, 0.0],
        }
    )
    ok, errors, _ = validate_dataset(bad_df, "movie")
    assert ok is False
    assert any("Duplicate" in e for e in errors)
    assert any("outside [0, 10]" in e for e in errors)
