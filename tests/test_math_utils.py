"""Automated tests for core Linear Algebra math functions."""

import numpy as np
import pytest

from utils.math_utils import (
    check_linear_independence,
    compute_determinant_info,
    cosine_similarity_matrix,
    cosine_similarity_pair,
    dot_product,
    euclidean_distance_matrix,
    euclidean_distance_pair,
    find_row_space_basis,
    matrix_add,
    matrix_multiply,
    matrix_rank,
    matrix_subtract,
    matrix_transpose,
    matrix_vector_multiply,
    normalize_vector,
    scalar_multiply,
    standard_basis,
    step_by_step_cosine,
    vector_add,
    vector_magnitude,
    vector_subtract,
)


def test_identical_vectors_cosine_is_one():
    u = [9.0, 8.0, 3.0, 5.0]
    assert np.isclose(cosine_similarity_pair(u, u), 1.0, atol=1e-9)


def test_orthogonal_vectors_cosine_is_zero():
    u = [1.0, 0.0, 1.0, 0.0]
    v = [0.0, 1.0, 0.0, 1.0]
    assert np.isclose(cosine_similarity_pair(u, v), 0.0, atol=1e-9)


def test_positive_scaled_vectors_cosine_is_one():
    u = [4.0, 2.0, 0.0, 2.0]
    v = scalar_multiply(u, 2.5)
    assert np.isclose(cosine_similarity_pair(u, v), 1.0, atol=1e-9)
    assert np.isclose(vector_magnitude(v), 2.5 * vector_magnitude(u), atol=1e-9)


def test_zero_vector_raises_value_error():
    zero = [0.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        normalize_vector(zero)
    with pytest.raises(ValueError):
        cosine_similarity_pair(zero, [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError):
        cosine_similarity_matrix(zero, [[1.0, 2.0, 3.0, 4.0]])


def test_vectorized_cosine_matches_pairwise():
    u = [7.5, 6.0, 8.0, 4.5]
    mat = np.array(
        [
            [9.0, 8.0, 3.0, 2.0],
            [2.0, 3.0, 9.5, 7.0],
            [7.5, 6.0, 8.0, 4.5],
            [0.0, 0.0, 0.0, 0.0],  # zero row handled safely
        ]
    )
    scores = cosine_similarity_matrix(u, mat)
    assert scores.shape == (4,)
    assert np.isclose(scores[0], cosine_similarity_pair(u, mat[0]))
    assert np.isclose(scores[1], cosine_similarity_pair(u, mat[1]))
    assert np.isclose(scores[2], 1.0)
    assert np.isclose(scores[3], 0.0)


def test_euclidean_distance_calculations():
    u = [1.0, 2.0, 3.0, 4.0]
    v = [4.0, 6.0, 3.0, 4.0]
    assert np.isclose(euclidean_distance_pair(u, v), 5.0)
    dists = euclidean_distance_matrix(u, [u, v])
    assert np.allclose(dists, [0.0, 5.0])


def test_vector_basic_ops():
    u = [2.0, 4.0, 6.0, 8.0]
    v = [1.0, 1.0, 1.0, 1.0]
    assert np.allclose(vector_add(u, v), [3.0, 5.0, 7.0, 9.0])
    assert np.allclose(vector_subtract(u, v), [1.0, 3.0, 5.0, 7.0])
    assert np.isclose(dot_product(u, v), 20.0)


def test_linear_independence_and_rank():
    ind = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=float)
    res_ind = check_linear_independence(ind)
    assert res_ind["is_independent"] is True
    assert res_ind["rank"] == 3

    dep = np.array([[2, 4, 6, 8], [1, 2, 3, 4], [0, 1, 0, 1]], dtype=float)
    res_dep = check_linear_independence(dep)
    assert res_dep["is_independent"] is False
    assert res_dep["rank"] == 2

    five_vecs = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 1, 1, 1]],
        dtype=float,
    )
    res_five = check_linear_independence(five_vecs)
    assert res_five["is_independent"] is False
    assert res_five["rank"] == 4


def test_standard_and_row_space_basis():
    eb = standard_basis(4)
    assert eb.shape == (4, 4)
    assert matrix_rank(eb) == 4

    mat = np.array(
        [
            [2, 4, 6, 8],
            [1, 2, 3, 4],  # dependent duplicate direction
            [0, 5, 1, 2],
            [3, 1, 0, 7],
        ],
        dtype=float,
    )
    basis_info = find_row_space_basis(mat)
    assert basis_info["is_valid_basis"] is True
    assert basis_info["target_rank"] == 3
    assert len(basis_info["indices"]) == 3
    assert matrix_rank(basis_info["basis_matrix"]) == 3


def test_determinant_known_matrices():
    mat2 = np.array([[4.0, 2.0], [1.0, 3.0]])
    info2 = compute_determinant_info(mat2)
    assert np.isclose(info2["determinant"], 10.0)
    assert info2["is_invertible"] is True

    eye4 = np.eye(4)
    info4 = compute_determinant_info(eye4)
    assert np.isclose(info4["determinant"], 1.0)
    assert info4["is_singular"] is False

    singular4 = np.array(
        [
            [1, 2, 3, 4],
            [2, 4, 6, 8],
            [0, 1, 0, 1],
            [1, 0, 1, 0],
        ],
        dtype=float,
    )
    info_sing = compute_determinant_info(singular4)
    assert np.isclose(info_sing["determinant"], 0.0)
    assert info_sing["is_singular"] is True

    with pytest.raises(ValueError):
        compute_determinant_info(np.ones((5, 4)))


def test_matrix_operations_and_shape_checks():
    a = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=float)
    b = np.array([[1, 1, 1, 1], [2, 2, 2, 2]], dtype=float)
    assert matrix_add(a, b).shape == (2, 4)
    assert matrix_subtract(a, b).shape == (2, 4)
    assert matrix_transpose(a).shape == (4, 2)
    assert matrix_vector_multiply(a, [1, 0, 0, 1]).tolist() == [5.0, 13.0]
    assert matrix_multiply(a, matrix_transpose(b)).shape == (2, 2)

    with pytest.raises(ValueError):
        matrix_add(a, np.ones((3, 4)))
    with pytest.raises(ValueError):
        matrix_multiply(a, b)


def test_step_by_step_cosine():
    res = step_by_step_cosine([10.0, 0.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0])
    assert np.isclose(res["cosine_similarity"], 1.0)
    assert np.isclose(res["similarity_percent"], 100.0)
    assert np.isclose(res["angle_degrees"], 0.0)
    assert np.isclose(res["euclidean_distance"], 5.0)
