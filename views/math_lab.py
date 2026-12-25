"""Interactive Mathematics Lab — Core Linear Algebra evaluation page."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from utils.math_utils import (
    AMBIENT_DIMENSION,
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    check_linear_independence,
    compute_determinant_info,
    cosine_similarity_matrix,
    cosine_similarity_pair,
    dot_product,
    find_row_space_basis,
    is_zero_vector,
    matrix_add,
    matrix_multiply,
    matrix_rank,
    matrix_subtract,
    matrix_transpose,
    matrix_vector_multiply,
    normalize_matrix_rows,
    normalize_vector,
    scalar_multiply,
    standard_basis,
    step_by_step_cosine,
    vector_add,
    vector_magnitude,
    vector_subtract,
)
from utils.visualization_utils import (
    bar_chart_compare,
    matrix_heatmap,
    radar_chart_compare,
    scatter_2d_projection,
    scatter_3d_projection,
)


def _item_options(df: pd.DataFrame) -> dict[str, dict]:
    """Create readable selector labels mapped to item rows."""
    opts: dict[str, dict] = {}
    for _, row in df.iterrows():
        prefix = "Movie" if row["category"] == "movie" else "Song"
        lbl = f"[{row['id']}] {row['title']} ({prefix} · {row['language']})"
        opts[lbl] = row.to_dict()
    return opts


def _fmt_vec(vec: np.ndarray, decimals: int = 2) -> str:
    return "[" + ", ".join(f"{float(x):.{decimals}f}" for x in vec) + "]"


def render_math_lab(movies_df: pd.DataFrame, songs_df: pd.DataFrame) -> None:
    """Render the complete interactive Linear Algebra Math Lab."""
    st.markdown("## 📐 Mathematics Lab — Linear Algebra in Action")
    st.caption(
        "Every calculation below executes live in **NumPy** using your active mood vector **U** "
        "and the real curated project datasets (no hardcoded outputs)."
    )

    combined = pd.concat([movies_df, songs_df], ignore_index=True)
    options = _item_options(combined)
    option_keys = list(options.keys())

    u = np.array(
        [
            st.session_state["happiness"],
            st.session_state["energy"],
            st.session_state["emotion"],
            st.session_state["relaxation"],
        ],
        dtype=np.float64,
    )
    if is_zero_vector(u):
        st.warning(
            "Your active mood vector is currently `[0, 0, 0, 0]`. "
            "Some calculators (like Cosine Similarity and Normalization) require a nonzero vector. "
            "Adjust the sliders in **Discover** or pick a non-zero test vector below."
        )
        u_calc = np.array([8.0, 7.0, 6.0, 5.0], dtype=np.float64)
        st.info(f"Using temporary demo vector `U = {_fmt_vec(u_calc, 1)}` for undefined zero-vector formulas.")
    else:
        u_calc = u

    st.markdown(
        f'<div class="vs-formula-box"><strong>Active User Vector:</strong> &nbsp; '
        f'<code style="color:#22D3EE;font-size:0.98rem;">U = {_fmt_vec(u_calc, 1)}</code> &nbsp; | &nbsp; '
        f'<strong>‖U‖</strong> = <code style="color:#34D399;">{vector_magnitude(u_calc):.3f}</code> &nbsp; | &nbsp; '
        f'<strong>Space:</strong> <code>ℝ^{AMBIENT_DIMENSION}</code></div>',
        unsafe_allow_html=True,
    )

    tabs = st.tabs(
        [
            "🧮 Cosine Calculator",
            "A. Scalars",
            "B. Vectors",
            "C. NumPy Rep.",
            "D. Independence",
            "E. Basis",
            "F. Dimension",
            "G. Matrix Ops",
            "H. Determinants",
        ]
    )

    # ---------------- LIVE COSINE SIMILARITY CALCULATOR ----------------
    with tabs[0]:
        st.markdown("### Live Step-by-Step Cosine Similarity Calculator")
        st.write(
            "Select any movie or song from the catalog to trace the exact mathematical pipeline "
            "from raw mood scalars to the final **Vibe Match (%)** and **Euclidean Distance**."
        )
        sel_key = st.selectbox("Select catalog item V", options=option_keys, key="calc_item")
        item = options[sel_key]
        v = np.array([float(item[c]) for c in FEATURE_COLUMNS], dtype=np.float64)
        res = step_by_step_cosine(u_calc, v, feature_labels=FEATURE_LABELS)

        st.markdown("#### Step 1 & Step 2 — Define User Vector U and Item Vector V")
        c1, c2 = st.columns(2)
        with c1:
            st.latex(
                rf"\mathbf{{U}} = [{u_calc[0]:.1f},\; {u_calc[1]:.1f},\; {u_calc[2]:.1f},\; {u_calc[3]:.1f}]"
            )
            st.caption("Components: `[Happiness, Energy, Emotion, Relaxation]`")
        with c2:
            st.latex(
                rf"\mathbf{{V}} = [{v[0]:.1f},\; {v[1]:.1f},\; {v[2]:.1f},\; {v[3]:.1f}]"
            )
            st.caption(f"Selected: **{item['title']}** ({item['language']} · {item['genre']})")

        st.markdown("#### Step 3 — Component Multiplication & Dot Product (U · V)")
        p = res["products"]
        st.latex(
            rf"\mathbf{{U}} \cdot \mathbf{{V}} = "
            rf"({u_calc[0]:.1f}\times{v[0]:.1f}) + ({u_calc[1]:.1f}\times{v[1]:.1f}) + "
            rf"({u_calc[2]:.1f}\times{v[2]:.1f}) + ({u_calc[3]:.1f}\times{v[3]:.1f})"
        )
        st.latex(
            rf"= {p[0]:.2f} + {p[1]:.2f} + {p[2]:.2f} + {p[3]:.2f} = \mathbf{{{res['dot_product']:.2f}}}"
        )

        st.markdown("#### Step 4 — Vector Magnitudes (L2 Norms)")
        n1, n2 = st.columns(2)
        with n1:
            st.latex(
                rf"\|\mathbf{{U}}\| = \sqrt{{{u_calc[0]:.1f}^2 + {u_calc[1]:.1f}^2 + {u_calc[2]:.1f}^2 + {u_calc[3]:.1f}^2}} = \mathbf{{{res['norm_user']:.4f}}}"
            )
        with n2:
            st.latex(
                rf"\|\mathbf{{V}}\| = \sqrt{{{v[0]:.1f}^2 + {v[1]:.1f}^2 + {v[2]:.1f}^2 + {v[3]:.1f}^2}} = \mathbf{{{res['norm_item']:.4f}}}"
            )

        st.markdown("#### Step 5 & Step 6 — Substitute into Cosine Similarity Formula")
        st.latex(
            rf"\cos(\theta) = \frac{{\mathbf{{U}} \cdot \mathbf{{V}}}}{{\|\mathbf{{U}}\| \cdot \|\mathbf{{V}}\|}} "
            rf"= \frac{{{res['dot_product']:.2f}}}{{{res['norm_user']:.4f} \times {res['norm_item']:.4f}}} "
            rf"= \frac{{{res['dot_product']:.2f}}}{{{res['denominator']:.4f}}} "
            rf"= \mathbf{{{res['cosine_similarity']:.6f}}}"
        )

        st.markdown("#### Step 7 — Vibe Match Percentage, Angle & Euclidean Comparison")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Cosine Similarity", f"{res['cosine_similarity']:.4f}")
        m2.metric("Vibe Match (%)", f"{res['similarity_percent']:.2f}%")
        m3.metric("Angle θ (degrees)", f"{res['angle_degrees']:.2f}°")
        m4.metric("Euclidean Distance", f"{res['euclidean_distance']:.3f}")

        st.success(f"**Numerical Explanation:** {res['explanation']['summary']}")
        st.latex(
            rf"d(\mathbf{{U}}, \mathbf{{V}}) = \|\mathbf{{U}} - \mathbf{{V}}\| = "
            rf"\sqrt{{({u_calc[0]-v[0]:.1f})^2 + ({u_calc[1]-v[1]:.1f})^2 + ({u_calc[2]-v[2]:.1f})^2 + ({u_calc[3]-v[3]:.1f})^2}} "
            rf"= \mathbf{{{res['euclidean_distance']:.4f}}}"
        )
        st.caption(
            "Interpretation: **Cosine similarity** compares vector *direction* (ideal for mood profile balance, invariant to positive scaling). "
            "**Euclidean distance** measures straight-line separation including *magnitude* differences."
        )

        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(
                radar_chart_compare(u_calc, v, user_label="User U", item_label=item["title"]),
                use_container_width=True,
            )
        with g2:
            st.plotly_chart(
                bar_chart_compare(u_calc, v, user_label="User U", item_label=item["title"]),
                use_container_width=True,
            )

    # ---------------- A. SCALARS ----------------
    with tabs[1]:
        st.markdown("### A. Scalars & Scalar Multiplication")
        st.markdown(
            "**Definition:** A **scalar** $k \\in \\mathbb{R}$ is a single real number. "
            "Every individual mood rating (e.g., Happiness = `8.5`) is a scalar. "
            "Multiplying a vector $\\mathbf{V}$ by a scalar $k$ scales every component uniformly."
        )
        st.latex(r"k\mathbf{V} = [k v_1,\; k v_2,\; k v_3,\; k v_4], \qquad \|k\mathbf{V}\| = |k|\cdot\|\mathbf{V}\|")

        s_col1, s_col2 = st.columns(2)
        with s_col1:
            s_item_key = st.selectbox("Choose an item", options=option_keys, key="scalar_item")
            s_feat = st.selectbox("Inspect a single scalar feature", options=FEATURE_LABELS, key="scalar_feat")
        with s_col2:
            k = st.slider("Scalar multiplier k", min_value=0.25, max_value=3.0, value=2.0, step=0.25, key="scalar_k")

        s_item = options[s_item_key]
        s_vec = np.array([float(s_item[c]) for c in FEATURE_COLUMNS], dtype=np.float64)
        f_idx = FEATURE_LABELS.index(s_feat)
        scaled_vec = scalar_multiply(s_vec, k)
        orig_norm = vector_magnitude(s_vec)
        scaled_norm = vector_magnitude(scaled_vec)
        sim_same = cosine_similarity_pair(s_vec, scaled_vec)

        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric(f"Scalar ({s_feat})", f"{s_vec[f_idx]:.1f}")
        mc2.metric("‖V‖ Original", f"{orig_norm:.3f}")
        mc3.metric(f"‖{k}·V‖ Scaled", f"{scaled_norm:.3f}")
        mc4.metric("cos(V, k·V)", f"{sim_same:.6f}")

        st.code(
            f"V       = {_fmt_vec(s_vec, 2)}   # original vector\n"
            f"{k} * V = {_fmt_vec(scaled_vec, 2)}   # scalar multiplication\n"
            f"Ratio ||k*V|| / ||V|| = {scaled_norm / orig_norm:.4f} (equals |k| = {abs(k):.4f})",
            language="python",
        )
        st.info(
            "**Why it matters in VibeSpace:** Positive uniform scaling changes vector length (intensity) "
            "but **does not change direction**, so cosine similarity remains exactly **1.000000**! "
            "For example, `[4, 2, 0, 2]` and `[8, 4, 0, 4]` represent the exact same mood balance."
        )

    # ---------------- B. VECTORS ----------------
    with tabs[2]:
        st.markdown("### B. Vectors & Vector Operations")
        st.markdown(
            "**Definition:** A **vector** in $\\mathbb{R}^4$ is an ordered 4-tuple of scalars representing magnitude and direction."
        )
        st.latex(r"\mathbf{U} = [u_1, u_2, u_3, u_4], \quad \mathbf{V} = [v_1, v_2, v_3, v_4], \quad \hat{\mathbf{U}} = \frac{\mathbf{U}}{\|\mathbf{U}\|}")

        v_item_key = st.selectbox("Select item vector V", options=option_keys, index=min(1, len(option_keys)-1), key="vec_item")
        v_item = options[v_item_key]
        v_vec = np.array([float(v_item[c]) for c in FEATURE_COLUMNS], dtype=np.float64)

        v_sum = vector_add(u_calc, v_vec)
        v_diff = vector_subtract(u_calc, v_vec)
        v_dot = dot_product(u_calc, v_vec)
        u_unit = normalize_vector(u_calc)
        v_unit = normalize_vector(v_vec)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("‖U‖", f"{vector_magnitude(u_calc):.3f}")
        c2.metric("‖V‖", f"{vector_magnitude(v_vec):.3f}")
        c3.metric("Dot Product U·V", f"{v_dot:.2f}")
        c4.metric("‖U - V‖ (Diff Norm)", f"{vector_magnitude(v_diff):.3f}")

        df_ops = pd.DataFrame(
            {
                "Operation": ["User U", f"Item V ({v_item['title']})", "Addition U + V", "Subtraction U − V", "Unit Û", "Unit V̂"],
                "Happiness": [u_calc[0], v_vec[0], v_sum[0], v_diff[0], u_unit[0], v_unit[0]],
                "Energy": [u_calc[1], v_vec[1], v_sum[1], v_diff[1], u_unit[1], v_unit[1]],
                "Emotion": [u_calc[2], v_vec[2], v_sum[2], v_diff[2], u_unit[2], v_unit[2]],
                "Relaxation": [u_calc[3], v_vec[3], v_sum[3], v_diff[3], u_unit[3], v_unit[3]],
            }
        )
        st.dataframe(df_ops.round(4), use_container_width=True, hide_index=True)

        vg1, vg2 = st.columns(2)
        with vg1:
            st.plotly_chart(radar_chart_compare(u_calc, v_vec, "User U", v_item["title"]), use_container_width=True)
        with vg2:
            st.plotly_chart(bar_chart_compare(u_calc, v_vec, "User U", v_item["title"]), use_container_width=True)

    # ---------------- C. NUMPY REPRESENTATION ----------------
    with tabs[3]:
        st.markdown("### C. NumPy Representation")
        st.write(
            "VibeSpace stores the user preference as a **1D NumPy array** of shape `(4,)` "
            "and each catalog dataset as a **2D NumPy matrix** of shape `(N, 4)` using `float64` precision "
            "for fast, vectorized linear algebra."
        )
        M_movies = movies_df[FEATURE_COLUMNS].astype(np.float64).to_numpy()
        M_songs = songs_df[FEATURE_COLUMNS].astype(np.float64).to_numpy()

        c1, c2, c3 = st.columns(3)
        c1.metric("User Vector U", f"shape {u_calc.shape} · {u_calc.ndim}D")
        c2.metric("Movies Matrix M", f"shape {M_movies.shape} · {M_movies.dtype}")
        c3.metric("Songs Matrix S", f"shape {M_songs.shape} · {M_songs.dtype}")

        st.code(
            f"""import numpy as np

# 1D user mood vector
u = np.array({_fmt_vec(u_calc, 1)}, dtype=np.float64)
# u.shape -> {u_calc.shape}, u.ndim -> {u_calc.ndim}, u.dtype -> {u_calc.dtype}

# 2D movie-feature matrix ({M_movies.shape[0]} rows × {M_movies.shape[1]} columns)
M_movies = movies_df[{FEATURE_COLUMNS}].to_numpy(dtype=np.float64)
# M_movies.shape -> {M_movies.shape}, M_movies.ndim -> {M_movies.ndim}

# Vectorized cosine similarity (no Python loops!)
u_norm = u / np.linalg.norm(u)
M_norm = M_movies / np.linalg.norm(M_movies, axis=1, keepdims=True)
scores = M_norm @ u_norm  # shape: ({M_movies.shape[0]},)""",
            language="python",
        )
        st.caption("First 5 rows of the live Movies matrix `M_movies`:")
        preview_df = pd.DataFrame(M_movies[:5], columns=FEATURE_LABELS, index=movies_df["title"].iloc[:5])
        st.dataframe(preview_df, use_container_width=True)

    # ---------------- D. LINEAR INDEPENDENCE ----------------
    with tabs[4]:
        st.markdown("### D. Linear Independence & Matrix Rank")
        st.markdown(
            "**Definition:** Vectors $\\mathbf{v}_1, \\dots, \\mathbf{v}_k \\in \\mathbb{R}^4$ are **linearly independent** "
            "if no vector can be written as a linear combination of the others — equivalently, "
            "$\\text{rank}(A) = k$ where $A$ stacks those vectors as rows."
        )
        st.info(
            "**Key Theorem:** In $\\mathbb{R}^4$, **at most 4 vectors** can be linearly independent. "
            "Any selection of 5 or more mood vectors is **guaranteed** to be linearly dependent."
        )

        preset_ex = st.radio(
            "Explore mode:",
            ["Custom dataset selection", "Independent example (3 vectors)", "Dependent example (scaled row)"],
            horizontal=True,
        )
        if preset_ex == "Independent example (3 vectors)":
            ind_mat = np.array([[8.0, 2.0, 1.0, 5.0], [2.0, 9.0, 4.0, 1.0], [1.0, 3.0, 9.0, 7.0]])
            ind_labels = ["Example v1", "Example v2", "Example v3"]
        elif preset_ex == "Dependent example (scaled row)":
            ind_mat = np.array([[8.0, 4.0, 2.0, 6.0], [2.0, 6.0, 8.0, 4.0], [4.0, 2.0, 1.0, 3.0]])
            ind_labels = ["v1 = [8,4,2,6]", "v2 = [2,6,8,4]", "v3 = 0.5·v1"]
        else:
            default_sel = option_keys[:4] if len(option_keys) >= 4 else option_keys
            picked = st.multiselect(
                "Select 1 to 8 catalog items to test independence:",
                options=option_keys,
                default=default_sel,
                key="indep_select",
            )
            if not picked:
                st.warning("Select at least one item to test linear independence.")
                ind_mat = None
                ind_labels = []
            else:
                ind_mat = np.array(
                    [[float(options[k][c]) for c in FEATURE_COLUMNS] for k in picked],
                    dtype=np.float64,
                )
                ind_labels = [options[k]["title"] for k in picked]

        if ind_mat is not None:
            info = check_linear_independence(ind_mat, tol=1e-8)
            ic1, ic2, ic3, ic4 = st.columns(4)
            ic1.metric("Selected Vectors (k)", info["num_vectors"])
            ic2.metric("Matrix Rank", info["rank"])
            ic3.metric("Ambient Dim", info["ambient_dim"])
            ic4.metric("Result", "Independent ✅" if info["is_independent"] else "Dependent ⚠️")

            st.dataframe(
                pd.DataFrame(ind_mat, index=ind_labels, columns=FEATURE_LABELS),
                use_container_width=True,
            )
            st.caption(f"**Tolerance:** `1e-8` · **Conclusion:** {info['explanation']}")

    # ---------------- E. BASIS ----------------
    with tabs[5]:
        st.markdown("### E. Basis — Standard Basis vs Dataset Row-Space Basis")
        st.markdown(
            "A **basis** of a vector space is a linearly independent set that spans the space. "
            "In $\\mathbb{R}^4$, the **standard basis** consists of the four mood axes:"
        )
        eb = standard_basis(AMBIENT_DIMENSION)
        st.latex(
            r"\mathbf{e}_1 = [1,0,0,0],\quad \mathbf{e}_2 = [0,1,0,0],\quad "
            r"\mathbf{e}_3 = [0,0,1,0],\quad \mathbf{e}_4 = [0,0,0,1]"
        )
        st.markdown("**Your Active User Vector as a Linear Combination of the Standard Basis:**")
        st.latex(
            rf"\mathbf{{U}} = {u_calc[0]:.1f}\mathbf{{e}}_1 + {u_calc[1]:.1f}\mathbf{{e}}_2 "
            rf"+ {u_calc[2]:.1f}\mathbf{{e}}_3 + {u_calc[3]:.1f}\mathbf{{e}}_4"
        )
        st.dataframe(
            pd.DataFrame(eb, index=["e1 (Happiness)", "e2 (Energy)", "e3 (Emotion)", "e4 (Relaxation)"], columns=FEATURE_LABELS),
            use_container_width=True,
        )

        st.markdown("#### Dataset-Derived Basis for the Row Space")
        ds_choice = st.radio("Choose dataset matrix:", ["Movies", "Songs", "Combined Catalog"], horizontal=True, key="basis_ds")
        basis_df = movies_df if ds_choice == "Movies" else (songs_df if ds_choice == "Songs" else combined)
        B_mat = basis_df[FEATURE_COLUMNS].astype(np.float64).to_numpy()
        b_info = find_row_space_basis(B_mat, labels=basis_df["title"].tolist())

        st.write(
            f"Starting from **{len(basis_df)}** rows in `{ds_choice}`, NumPy selected "
            f"**{len(b_info['indices'])}** linearly independent rows that form a basis for the matrix's row space. "
            f"Verified rank = **`{b_info['verified_rank']}`** (matches full matrix rank **`{b_info['target_rank']}`**)."
        )
        st.dataframe(
            pd.DataFrame(b_info["basis_matrix"], index=b_info["labels"], columns=FEATURE_LABELS),
            use_container_width=True,
        )
        st.caption(
            "**Important Distinction:** The *standard basis* $\\{\\mathbf{e}_1,\\mathbf{e}_2,\\mathbf{e}_3,\\mathbf{e}_4\\}$ "
            "represents pure single-mood axes of the ambient space $\\mathbb{R}^4$. "
            "The *dataset-derived basis* consists of real movies/songs whose mood vectors span the same subspace."
        )

    # ---------------- F. DIMENSION ----------------
    with tabs[6]:
        st.markdown("### F. Dimension vs Matrix Rank")
        M_all = combined[FEATURE_COLUMNS].astype(np.float64).to_numpy()
        M_m = movies_df[FEATURE_COLUMNS].astype(np.float64).to_numpy()
        M_s = songs_df[FEATURE_COLUMNS].astype(np.float64).to_numpy()
        rank_all = matrix_rank(M_all)

        dc1, dc2, dc3, dc4 = st.columns(4)
        dc1.metric("Ambient Space dim(ℝ⁴)", AMBIENT_DIMENSION)
        dc2.metric("Mood Features", len(FEATURE_COLUMNS))
        dc3.metric("Total Catalog Items", len(combined))
        dc4.metric("Rank (Span Dimension)", rank_all)

        st.markdown(
            f"""
            <div class="vs-note">
              Even though our combined dataset holds <strong>{len(combined)}</strong> items
              (shape <code>{M_all.shape}</code>: Movies <code>{M_m.shape}</code> + Songs <code>{M_s.shape}</code>),
              every item is described by <strong>4 mood features</strong>, so every vector lives in <strong>ℝ⁴</strong>.
              The <strong>dimension of the ambient feature space</strong> is always 4, while the
              <strong>matrix rank</strong> ({rank_all}) equals the dimension of the span of the actual catalog vectors
              (for a subset of items, rank can be less than 4!).
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Visualizing Lower-Dimensional Projections of ℝ⁴")
        st.caption("Because humans cannot directly see 4 orthogonal axes, these plots show **2D and 3D projections** — not the full 4D space.")
        p1, p2, p3 = st.columns(3)
        label_to_col = dict(zip(FEATURE_LABELS, FEATURE_COLUMNS))
        with p1:
            x_lbl = st.selectbox("X-axis", FEATURE_LABELS, index=0, key="dim_x")
        with p2:
            y_lbl = st.selectbox("Y-axis", FEATURE_LABELS, index=1, key="dim_y")
        with p3:
            z_lbl = st.selectbox("Z-axis (3D plot)", FEATURE_LABELS, index=2, key="dim_z")

        pt1, pt2 = st.tabs(["2D Projection", "3D Projection"])
        with pt1:
            st.plotly_chart(
                scatter_2d_projection(combined, label_to_col[x_lbl], label_to_col[y_lbl], user_vector=u_calc),
                use_container_width=True,
            )
        with pt2:
            st.plotly_chart(
                scatter_3d_projection(
                    combined,
                    label_to_col[x_lbl],
                    label_to_col[y_lbl],
                    label_to_col[z_lbl],
                    user_vector=u_calc,
                ),
                use_container_width=True,
            )

    # ---------------- G. MATRIX OPERATIONS ----------------
    with tabs[7]:
        st.markdown("### G. Matrix Operations & Vectorized Scoring")
        st.write(
            "Explore live matrix arithmetic using compatible slices of our real **Movies** and **Songs** matrices."
        )
        sample_n = st.slider("Matrix slice size (rows n)", min_value=3, max_value=12, value=5, key="mat_n")
        A = movies_df[FEATURE_COLUMNS].iloc[:sample_n].astype(np.float64).to_numpy()
        B = songs_df[FEATURE_COLUMNS].iloc[:sample_n].astype(np.float64).to_numpy()
        a_labels = movies_df["title"].iloc[:sample_n].tolist()
        b_labels = songs_df["title"].iloc[:sample_n].tolist()

        op_choice = st.selectbox(
            "Select Matrix Operation",
            [
                "Matrix-Vector Multiply: A @ U (All Dot Products at Once)",
                "Normalized Matrix-Vector Multiply: A_norm @ U_norm (Cosine Scores)",
                "Matrix Addition: A + B (Compatible n×4)",
                "Matrix Subtraction: A − B (Compatible n×4)",
                "Scalar Multiplication: k · A",
                "Matrix Transpose: Aᵀ (4×n)",
                "Matrix Multiplication: A @ Bᵀ (n×n Cross Dot Products)",
            ],
        )

        if op_choice.startswith("Matrix-Vector"):
            res_vec = matrix_vector_multiply(A, u_calc)
            st.latex(rf"A_{{{sample_n}\times 4}} \cdot \mathbf{{U}}_{{4\times 1}} = \mathbf{{d}}_{{{sample_n}\times 1}}")
            st.caption(f"Shapes: `A {A.shape} @ U {u_calc.shape} → {res_vec.shape}` | Rank(A) = `{matrix_rank(A)}`")
            st.dataframe(
                pd.DataFrame({"Movie": a_labels, "Dot Product (Aᵢ · U)": np.round(res_vec, 2)}),
                use_container_width=True,
                hide_index=True,
            )
        elif op_choice.startswith("Normalized"):
            A_norm, _ = normalize_matrix_rows(A)
            u_norm = normalize_vector(u_calc)
            scores = cosine_similarity_matrix(u_calc, A)
            st.latex(rf"A_{{\text{{norm}}}} \cdot \hat{{\mathbf{{U}}}} = \cos(\theta)_{{{sample_n}\times 1}}")
            st.caption(f"Shapes: `A_norm {A_norm.shape} @ u_norm {u_norm.shape} → {scores.shape}` | Exact core engine operation!")
            st.dataframe(
                pd.DataFrame(
                    {
                        "Movie": a_labels,
                        "Cosine Score": np.round(scores, 4),
                        "Vibe Match (%)": np.round(scores * 100, 2),
                    }
                ).sort_values("Cosine Score", ascending=False),
                use_container_width=True,
                hide_index=True,
            )
        elif op_choice.startswith("Matrix Addition"):
            res_m = matrix_add(A, B)
            st.caption(f"Shapes: `A {A.shape} + B {B.shape} → {res_m.shape}` (Ranks: A={matrix_rank(A)}, B={matrix_rank(B)})")
            st.dataframe(pd.DataFrame(res_m, columns=FEATURE_LABELS, index=[f"Row {i+1}" for i in range(sample_n)]), use_container_width=True)
        elif op_choice.startswith("Matrix Subtraction"):
            res_m = matrix_subtract(A, B)
            st.caption(f"Shapes: `A {A.shape} − B {B.shape} → {res_m.shape}`")
            st.dataframe(pd.DataFrame(res_m, columns=FEATURE_LABELS, index=[f"Row {i+1}" for i in range(sample_n)]), use_container_width=True)
        elif op_choice.startswith("Scalar Multiplication"):
            mk = st.slider("Scalar k", 0.5, 3.0, 1.5, 0.5, key="mat_k")
            res_m = scalar_multiply(A, mk)
            st.caption(f"Shapes: `{mk} × A {A.shape} → {res_m.shape}`")
            st.dataframe(pd.DataFrame(res_m, columns=FEATURE_LABELS, index=a_labels), use_container_width=True)
        elif op_choice.startswith("Matrix Transpose"):
            At = matrix_transpose(A)
            st.caption(f"Shapes: `A {A.shape} → Aᵀ {At.shape}` | Rank(Aᵀ) = `{matrix_rank(At)}`")
            st.dataframe(pd.DataFrame(At, index=FEATURE_LABELS, columns=a_labels), use_container_width=True)
        else:
            ABt = matrix_multiply(A, matrix_transpose(B))
            st.caption(f"Shapes: `A {A.shape} @ Bᵀ {B.T.shape} → {ABt.shape}` | Entry (i,j) is dot product of Movie i & Song j")
            st.dataframe(pd.DataFrame(np.round(ABt, 1), index=a_labels, columns=b_labels), use_container_width=True)

        st.markdown("#### Interactive Feature Matrix Heatmap")
        hm_cat = st.radio("Heatmap Dataset:", ["Movies (first 20)", "Songs (first 20)"], horizontal=True, key="hm_cat")
        hm_df = movies_df.head(20) if "Movies" in hm_cat else songs_df.head(20)
        hm_mat = hm_df[FEATURE_COLUMNS].astype(np.float64).to_numpy()
        st.plotly_chart(
            matrix_heatmap(hm_mat, row_labels=hm_df["title"].tolist(), title=f"{hm_cat} Feature Matrix Heatmap", height=480),
            use_container_width=True,
        )

    # ---------------- H. DETERMINANTS ----------------
    with tabs[8]:
        st.markdown("### H. Determinants (Square Matrices Only)")
        st.markdown(
            "The **determinant** is a scalar defined **only for square matrices** ($n \\times n$). "
            "In VibeSpace, determinants are used to test whether **4 mood vectors** form an invertible matrix "
            "(linearly independent rows/columns) — **not** to rank recommendations directly, and **never** on the full non-square dataset matrix."
        )

        # Quick 2x2 educational example
        with st.expander("📘 Simple 2×2 Determinant Warm-Up"):
            st.latex(r"\det\begin{bmatrix} a & b \\ c & d \end{bmatrix} = ad - bc")
            c_a, c_b, c_c, c_d = st.columns(4)
            a = c_a.number_input("a", value=4.0, key="det2_a")
            b = c_b.number_input("b", value=2.0, key="det2_b")
            c = c_c.number_input("c", value=1.0, key="det2_c")
            d = c_d.number_input("d", value=3.0, key="det2_d")
            mat2 = np.array([[a, b], [c, d]])
            d2_info = compute_determinant_info(mat2)
            st.latex(rf"\det = ({a:.1f})({d:.1f}) - ({b:.1f})({c:.1f}) = \mathbf{{{d2_info['determinant']:.4f}}}")
            st.caption(
                f"Rank: `{d2_info['rank']}` · Status: "
                + ("**Singular (non-invertible)**" if d2_info["is_singular"] else "**Invertible (independent rows/cols)**")
            )

        st.markdown("#### Build a 4×4 Square Matrix from Any 4 Catalog Items")
        default_4 = option_keys[:4] if len(option_keys) >= 4 else option_keys
        det_sel = st.multiselect(
            "Select **exactly 4** movies or songs:",
            options=option_keys,
            default=default_4,
            max_selections=4,
            key="det_4_select",
        )
        if len(det_sel) != 4:
            st.warning(f"Please select **exactly 4** items to construct a 4×4 square matrix (currently selected: {len(det_sel)}).")
        else:
            det_mat = np.array(
                [[float(options[k][c]) for c in FEATURE_COLUMNS] for k in det_sel],
                dtype=np.float64,
            )
            det_labels = [options[k]["title"] for k in det_sel]
            d_info = compute_determinant_info(det_mat, tol=1e-6)

            st.dataframe(pd.DataFrame(det_mat, index=det_labels, columns=FEATURE_LABELS), use_container_width=True)
            dc1, dc2, dc3, dc4 = st.columns(4)
            dc1.metric("det(A)", f"{d_info['determinant']:.4f}")
            dc2.metric("Matrix Rank", f"{d_info['rank']} / 4")
            dc3.metric("Numerically Singular?", "Yes ⚠️" if d_info["is_singular"] else "No ✅")
            dc4.metric("Rows Independent?", "No" if d_info["is_singular"] else "Yes ✅")

            if d_info["is_singular"]:
                st.warning(
                    "The determinant is zero (or numerically near zero within tolerance `1e-6`) and rank < 4, "
                    "so this 4×4 matrix is **singular (non-invertible)** and its rows are **linearly dependent**."
                )
            else:
                st.success(
                    f"Because `det(A) = {d_info['determinant']:.4f} ≠ 0` and `rank(A) = 4`, "
                    "this 4×4 matrix is **invertible** and its 4 mood vectors form a **basis of ℝ⁴**!"
                )
