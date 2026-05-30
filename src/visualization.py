"""Visualization helpers for networks, timelines, and heatmaps."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_FIGSIZE,
    FIGURE_DPI,
    FIGURE_FORMAT,
    OUTPUT_FIGURES,
    SECTOR_COLORS,
    STRESS_PERIODS,
)


def export_figure(fig: plt.Figure, filename: str, dpi: int = FIGURE_DPI) -> Path:
    """Save figure to outputs/figures/ and return the path."""
    OUTPUT_FIGURES.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_FIGURES / filename
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _sector_color(sector: str) -> str:
    return SECTOR_COLORS.get(sector, "#999999")


def plot_network(
    G: nx.Graph,
    node_color_attr: str | None = "sector",
    title: str = "Network",
    figsize: tuple = DEFAULT_FIGSIZE,
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """Draw a spring-layout network graph colored by a node attribute."""
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    pos = nx.spring_layout(G, seed=42, k=1.5 / np.sqrt(max(G.number_of_nodes(), 1)))
    if node_color_attr and nx.get_node_attributes(G, node_color_attr):
        attrs = nx.get_node_attributes(G, node_color_attr)
        colors = [_sector_color(attrs.get(n, "Unknown")) for n in G.nodes()]
    else:
        colors = "#1f77b4"

    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.15, width=0.5)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors, node_size=40, alpha=0.8)

    hub_nodes = sorted(G.degree(), key=lambda x: x[1], reverse=True)[:10]
    hub_labels = {n: n for n, _ in hub_nodes}
    nx.draw_networkx_labels(G, pos, hub_labels, ax=ax, font_size=7)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.axis("off")
    return fig


def plot_network_by_community(
    G: nx.Graph,
    partition: dict[str, int],
    title: str = "Communities",
    figsize: tuple = DEFAULT_FIGSIZE,
) -> plt.Figure:
    """Draw a network with nodes colored by community."""
    fig, ax = plt.subplots(figsize=figsize)
    pos = nx.spring_layout(G, seed=42, k=1.5 / np.sqrt(max(G.number_of_nodes(), 1)))

    cmap = plt.cm.get_cmap("tab20", max(partition.values()) + 1)
    colors = [cmap(partition.get(n, 0)) for n in G.nodes()]

    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.1, width=0.5)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors, node_size=40, alpha=0.8)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.axis("off")
    return fig


def plot_metric_timeline(
    times: list,
    values: list[float],
    ylabel: str,
    title: str,
    stress_periods: dict | None = None,
    figsize: tuple = DEFAULT_FIGSIZE,
) -> plt.Figure:
    """Line plot of a metric over time with optional stress-period shading."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(times, values, linewidth=1.5, color="#1f77b4")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.tick_params(axis="x", rotation=45)

    if stress_periods is None:
        stress_periods = STRESS_PERIODS
    stress_colors = plt.cm.Set2.colors
    color_map = {
        label: stress_colors[i % len(stress_colors)]
        for i, label in enumerate(stress_periods.keys())
    }
    for label, (s, e) in stress_periods.items():
        ax.axvspan(
            pd.Timestamp(s),
            pd.Timestamp(e),
            alpha=0.2,
            color=color_map[label],
            label=label,
        )

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    if by_label:
        ax.legend(by_label.values(), by_label.keys(), fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def plot_centrality_bar(
    centrality_df: pd.DataFrame,
    metric: str,
    top_n: int = 15,
    title: str | None = None,
    figsize: tuple = (10, 6),
) -> plt.Figure:
    """Horizontal bar chart of the top-N nodes by a centrality metric."""
    top = centrality_df.nlargest(top_n, metric)
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(top["ticker"], top[metric], color="#1f77b4")
    ax.invert_yaxis()
    ax.set_xlabel(metric.replace("_", " ").title())
    ax.set_title(title or f"Top {top_n} by {metric}", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_heatmap(
    matrix: pd.DataFrame,
    title: str = "Heatmap",
    cmap: str = "YlOrRd",
    figsize: tuple = (10, 8),
) -> plt.Figure:
    """Plot a heatmap from a DataFrame."""
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(matrix.values, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index, fontsize=8)
    ax.set_title(title, fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return fig


def plot_mst(
    T: nx.Graph,
    sector_map: dict[str, str] | None = None,
    title: str = "Minimum Spanning Tree",
    figsize: tuple = (14, 10),
) -> plt.Figure:
    """Draw a minimum spanning tree with sector coloring."""
    fig, ax = plt.subplots(figsize=figsize)
    pos = nx.spring_layout(T, seed=42, k=2.0 / np.sqrt(max(T.number_of_nodes(), 1)))

    if sector_map:
        colors = [_sector_color(sector_map.get(n, "Unknown")) for n in T.nodes()]
    else:
        colors = "#1f77b4"

    nx.draw_networkx_edges(T, pos, ax=ax, alpha=0.4, width=1.0)
    nx.draw_networkx_nodes(T, pos, ax=ax, node_color=colors, node_size=60, alpha=0.9)
    nx.draw_networkx_labels(T, pos, ax=ax, font_size=6)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.axis("off")
    fig.tight_layout()
    return fig


def plot_robustness_curves(
    df: pd.DataFrame,
    title: str = "Network Robustness",
    figsize: tuple = DEFAULT_FIGSIZE,
) -> plt.Figure:
    """Plot giant component fraction vs. fraction of removed nodes."""
    fig, ax = plt.subplots(figsize=figsize)
    for strategy, group in df.groupby("strategy"):
        ax.plot(group["fraction_removed"], group["giant_component_fraction"],
                label=strategy.replace("_", " ").title(), linewidth=1.5)
    ax.set_xlabel("Fraction of Nodes Removed")
    ax.set_ylabel("Giant Component Fraction")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    return fig
