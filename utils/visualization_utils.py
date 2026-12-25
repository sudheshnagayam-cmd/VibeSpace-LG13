"""Plotly visualization builders styled for the VibeSpace dark theme."""

from __future__ import annotations

from typing import Optional, Sequence
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.math_utils import FEATURE_COLUMNS, FEATURE_LABELS

BG_COLOR = "rgba(0,0,0,0)"
PAPER_COLOR = "rgba(0,0,0,0)"
GRID_COLOR = "rgba(148,163,184,0.16)"
TEXT_COLOR = "#E2E8F0"
MUTED_COLOR = "#94A3B8"
PRIMARY = "#8B5CF6"
SECONDARY = "#22D3EE"
SUCCESS = "#34D399"
AMBER = "#FBBF24"
PINK = "#EC4899"
PALETTE = [PRIMARY, SECONDARY, SUCCESS, AMBER, PINK, "#60A5FA", "#F97316"]


def _apply_dark_layout(
    fig: go.Figure,
    title: str = "",
    height: int = 340,
    margin: Optional[dict] = None,
) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT_COLOR, family="Inter, sans-serif"), x=0.02)
        if title
        else None,
        paper_bgcolor=PAPER_COLOR,
        plot_bgcolor=BG_COLOR,
        font=dict(color=TEXT_COLOR, family="Inter, sans-serif", size=12),
        height=height,
        margin=margin or dict(l=28, r=24, t=44 if title else 22, b=36),
        legend=dict(
            bgcolor="rgba(17,24,39,0.55)",
            bordercolor="rgba(148,163,184,0.2)",
            borderwidth=1,
            font=dict(size=11, color=TEXT_COLOR),
        ),
        hoverlabel=dict(
            bgcolor="#111827",
            bordercolor=PRIMARY,
            font=dict(color=TEXT_COLOR, size=12),
        ),
    )
    return fig


def radar_chart_single(vector: Sequence[float], label: str = "Your Vibe", height: int = 310) -> go.Figure:
    """Radar chart for a single 4D mood vector."""
    vals = list(vector) + [vector[0]]
    cats = FEATURE_LABELS + [FEATURE_LABELS[0]]
    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=vals,
            theta=cats,
            fill="toself",
            name=label,
            line=dict(color=SECONDARY, width=2.5),
            fillcolor="rgba(34,211,238,0.24)",
            marker=dict(size=7, color=SECONDARY),
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(17,24,39,0.45)",
            radialaxis=dict(
                visible=True,
                range=[0, 10],
                tickvals=[0, 2.5, 5, 7.5, 10],
                gridcolor=GRID_COLOR,
                tickfont=dict(size=9, color=MUTED_COLOR),
            ),
            angularaxis=dict(
                gridcolor=GRID_COLOR,
                linecolor=GRID_COLOR,
                tickfont=dict(size=12, color=TEXT_COLOR),
            ),
        ),
        showlegend=False,
    )
    return _apply_dark_layout(fig, height=height, margin=dict(l=46, r=46, t=28, b=28))


def radar_chart_compare(
    user_vector: Sequence[float],
    item_vector: Sequence[float],
    user_label: str = "Your Vibe",
    item_label: str = "Selected Item",
    height: int = 340,
) -> go.Figure:
    """Overlay radar chart comparing user vector and item vector."""
    cats = FEATURE_LABELS + [FEATURE_LABELS[0]]
    u_vals = list(user_vector) + [user_vector[0]]
    v_vals = list(item_vector) + [item_vector[0]]
    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=u_vals,
            theta=cats,
            fill="toself",
            name=user_label,
            line=dict(color=SECONDARY, width=2.5),
            fillcolor="rgba(34,211,238,0.22)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=v_vals,
            theta=cats,
            fill="toself",
            name=item_label,
            line=dict(color=PRIMARY, width=2.5),
            fillcolor="rgba(139,92,246,0.22)",
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(17,24,39,0.45)",
            radialaxis=dict(
                visible=True,
                range=[0, 10],
                gridcolor=GRID_COLOR,
                tickfont=dict(size=9, color=MUTED_COLOR),
            ),
            angularaxis=dict(
                gridcolor=GRID_COLOR,
                linecolor=GRID_COLOR,
                tickfont=dict(size=12, color=TEXT_COLOR),
            ),
        ),
    )
    return _apply_dark_layout(
        fig,
        title="Vector Shape Comparison",
        height=height,
        margin=dict(l=48, r=48, t=44, b=44),
    )


def bar_chart_vector(vector: Sequence[float], title: str = "Mood Scalar Components", height: int = 280) -> go.Figure:
    """Vertical bar chart of the four scalar ratings in a mood vector."""
    colors = [AMBER, "#F97316", PINK, SUCCESS]
    fig = go.Figure(
        go.Bar(
            x=FEATURE_LABELS,
            y=list(vector),
            marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.12)", width=1)),
            text=[f"{v:.1f}" for v in vector],
            textposition="outside",
            textfont=dict(color=TEXT_COLOR, size=12),
        )
    )
    fig.update_yaxes(range=[0, 11.4], gridcolor=GRID_COLOR, title="Rating (0–10)")
    fig.update_xaxes(showgrid=False)
    return _apply_dark_layout(fig, title=title, height=height)


def bar_chart_compare(
    user_vector: Sequence[float],
    item_vector: Sequence[float],
    user_label: str = "User Vector U",
    item_label: str = "Item Vector V",
    title: str = "Component-by-Component Comparison",
    height: int = 330,
) -> go.Figure:
    """Grouped bar chart comparing user and item mood vectors."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name=user_label,
            x=FEATURE_LABELS,
            y=list(user_vector),
            marker_color=SECONDARY,
            text=[f"{v:.1f}" for v in user_vector],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name=item_label,
            x=FEATURE_LABELS,
            y=list(item_vector),
            marker_color=PRIMARY,
            text=[f"{v:.1f}" for v in item_vector],
            textposition="outside",
        )
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 11.6], gridcolor=GRID_COLOR, title="Rating (0–10)")
    fig.update_xaxes(showgrid=False)
    return _apply_dark_layout(fig, title=title, height=height)


def similarity_bar_chart(results_df: pd.DataFrame, height: int = 340) -> go.Figure:
    """Horizontal bar chart of top recommendation similarity scores."""
    plot_df = results_df.copy().iloc[::-1]
    labels = [
        f"{r['title']} ({'Movie' if r['category']=='movie' else 'Song'})"
        for _, r in plot_df.iterrows()
    ]
    colors = [SUCCESS if i == len(plot_df) - 1 else PRIMARY for i in range(len(plot_df))]
    fig = go.Figure(
        go.Bar(
            y=labels,
            x=plot_df["match_percent"],
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.1)", width=0.8)),
            text=[f"{v:.1f}%" for v in plot_df["match_percent"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Vibe Match: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_xaxes(range=[0, 112], gridcolor=GRID_COLOR, title="Vibe Match (Cosine Similarity %)")
    fig.update_yaxes(showgrid=False, tickfont=dict(size=11))
    return _apply_dark_layout(
        fig,
        title="Top Recommendation Similarity Scores",
        height=max(height, 42 * len(plot_df) + 70),
        margin=dict(l=18, r=36, t=44, b=36),
    )


def ranking_comparison_chart(compared_df: pd.DataFrame, top_n: int = 10, height: int = 360) -> go.Figure:
    """Scatter plot comparing Cosine Similarity vs Euclidean Distance rankings."""
    plot_df = compared_df.sort_values("cosine_rank").head(top_n).copy()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df["cosine_rank"],
            y=plot_df["euclidean_rank"],
            mode="markers+text",
            text=plot_df["title"].apply(lambda t: t if len(t) <= 16 else t[:15] + "…"),
            textposition="top center",
            textfont=dict(size=10, color=TEXT_COLOR),
            marker=dict(
                size=12,
                color=plot_df["match_percent"],
                colorscale=[[0, PRIMARY], [0.5, SECONDARY], [1, SUCCESS]],
                showscale=True,
                colorbar=dict(title="Match %", tickfont=dict(color=TEXT_COLOR)),
                line=dict(color="#0B1020", width=1.2),
            ),
            hovertemplate=(
                "<b>%{text}</b><br>Cosine Rank: #%{x}<br>"
                "Euclidean Rank: #%{y}<br>Similarity: %{marker.color:.2f}%<extra></extra>"
            ),
        )
    )
    max_r = max(int(plot_df["cosine_rank"].max()), int(plot_df["euclidean_rank"].max()), top_n)
    fig.add_trace(
        go.Scatter(
            x=[1, max_r],
            y=[1, max_r],
            mode="lines",
            name="Identical Rank Line",
            line=dict(color=MUTED_COLOR, dash="dash", width=1.5),
            showlegend=True,
        )
    )
    fig.update_xaxes(title="Cosine Similarity Rank (lower is better)", gridcolor=GRID_COLOR, dtick=1)
    fig.update_yaxes(title="Euclidean Distance Rank (lower is better)", gridcolor=GRID_COLOR)
    return _apply_dark_layout(
        fig,
        title="Cosine Rank vs Euclidean Rank",
        height=height,
    )


def matrix_heatmap(
    matrix: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str] = FEATURE_LABELS,
    title: str = "Item-Feature Matrix Heatmap",
    height: int = 420,
) -> go.Figure:
    """Interactive heatmap displaying numerical matrix values."""
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=list(col_labels),
            y=list(row_labels),
            colorscale=[[0.0, "#0F172A"], [0.35, "#4C1D95"], [0.7, "#8B5CF6"], [1.0, "#22D3EE"]],
            zmin=0,
            zmax=10,
            colorbar=dict(title="Scalar", tickfont=dict(color=TEXT_COLOR)),
            hovertemplate="Item: %{y}<br>Dimension: %{x}<br>Value: %{z:.1f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=10))
    return _apply_dark_layout(fig, title=title, height=height, margin=dict(l=20, r=20, t=44, b=36))


def mood_distribution_chart(df: pd.DataFrame, title: str = "Mood Rating Distributions", height: int = 330) -> go.Figure:
    """Box plot showing distribution of each curated mood scalar across items."""
    melted = df.melt(
        value_vars=FEATURE_COLUMNS,
        var_name="Dimension",
        value_name="Rating",
    )
    label_map = dict(zip(FEATURE_COLUMNS, FEATURE_LABELS))
    melted["Dimension"] = melted["Dimension"].map(label_map)
    fig = px.box(
        melted,
        x="Dimension",
        y="Rating",
        color="Dimension",
        color_discrete_sequence=[AMBER, "#F97316", PINK, SUCCESS],
        points="outliers",
    )
    fig.update_yaxes(range=[-0.4, 10.6], gridcolor=GRID_COLOR, title="Curated Rating (0–10)")
    fig.update_xaxes(showgrid=False, title="")
    fig.update_layout(showlegend=False)
    return _apply_dark_layout(fig, title=title, height=height)


def category_count_chart(
    df: pd.DataFrame,
    column: str,
    title: str,
    height: int = 310,
) -> go.Figure:
    """Clean horizontal/vertical bar chart for Language or Genre distributions."""
    counts = df[column].value_counts().reset_index()
    counts.columns = [column, "Count"]
    if len(counts) > 8:
        counts = counts.head(10).iloc[::-1]
        fig = go.Figure(
            go.Bar(
                y=counts[column],
                x=counts["Count"],
                orientation="h",
                marker_color=SECONDARY,
                text=counts["Count"],
                textposition="outside",
            )
        )
        fig.update_xaxes(gridcolor=GRID_COLOR, title="Items")
        fig.update_yaxes(showgrid=False)
    else:
        fig = go.Figure(
            go.Bar(
                x=counts[column],
                y=counts["Count"],
                marker_color=PALETTE[: len(counts)],
                text=counts["Count"],
                textposition="outside",
            )
        )
        fig.update_yaxes(gridcolor=GRID_COLOR, title="Items", range=[0, counts["Count"].max() * 1.2])
        fig.update_xaxes(showgrid=False)
    return _apply_dark_layout(fig, title=title, height=height)


def scatter_2d_projection(
    df: pd.DataFrame,
    x_dim: str,
    y_dim: str,
    user_vector: Optional[Sequence[float]] = None,
    height: int = 390,
) -> go.Figure:
    """2D projection of the 4D mood space onto two chosen axes."""
    label_map = dict(zip(FEATURE_COLUMNS, FEATURE_LABELS))
    fig = go.Figure()
    for cat, color, name in [("movie", PRIMARY, "Movies"), ("song", SECONDARY, "Songs")]:
        sub = df[df["category"] == cat] if "category" in df.columns else df
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub[x_dim],
                y=sub[y_dim],
                mode="markers",
                name=name,
                marker=dict(size=9, color=color, opacity=0.82, line=dict(color="#0B1020", width=0.8)),
                text=sub["title"],
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    f"{label_map[x_dim]}: %{{x:.1f}}<br>"
                    f"{label_map[y_dim]}: %{{y:.1f}}<extra></extra>"
                ),
            )
        )
    if user_vector is not None:
        xi = FEATURE_COLUMNS.index(x_dim)
        yi = FEATURE_COLUMNS.index(y_dim)
        fig.add_trace(
            go.Scatter(
                x=[user_vector[xi]],
                y=[user_vector[yi]],
                mode="markers+text",
                name="Your Vibe (U)",
                text=["YOU"],
                textposition="top center",
                marker=dict(size=16, color=SUCCESS, symbol="star", line=dict(color="#FFFFFF", width=1.2)),
            )
        )
    fig.update_xaxes(range=[0, 10.6], gridcolor=GRID_COLOR, title=f"{label_map[x_dim]} (0–10)")
    fig.update_yaxes(range=[0, 10.6], gridcolor=GRID_COLOR, title=f"{label_map[y_dim]} (0–10)")
    return _apply_dark_layout(
        fig,
        title=f"2D Projection of ℝ⁴ Space ({label_map[x_dim]} vs {label_map[y_dim]})",
        height=height,
    )


def scatter_3d_projection(
    df: pd.DataFrame,
    x_dim: str,
    y_dim: str,
    z_dim: str,
    user_vector: Optional[Sequence[float]] = None,
    height: int = 460,
) -> go.Figure:
    """3D projection of the 4D mood space onto three chosen axes."""
    label_map = dict(zip(FEATURE_COLUMNS, FEATURE_LABELS))
    fig = go.Figure()
    for cat, color, name in [("movie", PRIMARY, "Movies"), ("song", SECONDARY, "Songs")]:
        sub = df[df["category"] == cat] if "category" in df.columns else df
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter3d(
                x=sub[x_dim],
                y=sub[y_dim],
                z=sub[z_dim],
                mode="markers",
                name=name,
                marker=dict(size=5.5, color=color, opacity=0.84),
                text=sub["title"],
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    f"{label_map[x_dim]}: %{{x:.1f}}<br>"
                    f"{label_map[y_dim]}: %{{y:.1f}}<br>"
                    f"{label_map[z_dim]}: %{{z:.1f}}<extra></extra>"
                ),
            )
        )
    if user_vector is not None:
        xi = FEATURE_COLUMNS.index(x_dim)
        yi = FEATURE_COLUMNS.index(y_dim)
        zi = FEATURE_COLUMNS.index(z_dim)
        fig.add_trace(
            go.Scatter3d(
                x=[user_vector[xi]],
                y=[user_vector[yi]],
                z=[user_vector[zi]],
                mode="markers",
                name="Your Vibe (U)",
                marker=dict(size=10, color=SUCCESS, symbol="diamond"),
            )
        )
    fig.update_layout(
        scene=dict(
            xaxis=dict(title=label_map[x_dim], range=[0, 10], gridcolor=GRID_COLOR, backgroundcolor="#0F172A"),
            yaxis=dict(title=label_map[y_dim], range=[0, 10], gridcolor=GRID_COLOR, backgroundcolor="#0F172A"),
            zaxis=dict(title=label_map[z_dim], range=[0, 10], gridcolor=GRID_COLOR, backgroundcolor="#0F172A"),
        )
    )
    return _apply_dark_layout(
        fig,
        title=f"3D Projection of ℝ⁴ Space ({label_map[x_dim]}, {label_map[y_dim]}, {label_map[z_dim]})",
        height=height,
        margin=dict(l=0, r=0, t=42, b=0),
    )
