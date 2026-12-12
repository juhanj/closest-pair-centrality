#!/usr/bin/env python3
"""Plot per-run pairness and centrality distributions.

    python plot_pairness_runs.py
    python plot_pairness_runs.py --n-points 1000

Requires pandas, numpy and matplotlib. Saves the scatter and per-algorithm
hexbin figures to results/figures, with the dataset name and an _r suffix.
The scatter legend moves outside if it covers a point. Rows with missing pairness or
centrality, and runs flagged as returning no pair, are excluded and reported.
The means use only the remaining runs. Select --n-points for multi-size data.
On the logarithmic axis, zero values are shown below the smallest positive
value; means are calculated from the original values. Algorithm colours match
the aggregate plotter even when the summaries contain different ID sets.
Centrality gap is distance to the dataset median as a percentage of the
average point distance to the median.
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from plot_pairness_vs_centrality import Y_LABEL, algorithm_colors, figure_dataset_name, logarithmic_positions, place_legend, select_point_count


HERE = Path(__file__).resolve().parent
X_COLUMN = "pairness_distance_rank_pct"
Y_COLUMN = "centrality_ratio_to_average"


def load_runs(summary_path, n_points=None):
	runs = pd.read_csv(summary_path, dtype={"algorithmID": str})
	if runs.empty:
		raise ValueError("The run summary contains no data")
	if ("centrality_center_definition" not in runs
			or not runs["centrality_center_definition"].eq("median_center_v1").all()):
		print("Warning: summary may use older centrality centers; rerun the experiment for median-center metrics",
			  file=sys.stderr)
	runs = select_point_count(runs, n_points)
	if Y_COLUMN not in runs and "centrality_normalized" in runs:
		runs[Y_COLUMN] = runs["centrality_normalized"]
	columns = ["algorithmID", X_COLUMN, Y_COLUMN]
	missing = [column for column in columns if column not in runs]
	if missing:
		raise ValueError(f"Missing run summary columns: {', '.join(missing)}")
	if runs["algorithmID"].isna().any() or runs["algorithmID"].str.strip().eq("").any():
		raise ValueError("The run summary contains missing algorithm IDs")
	colors = algorithm_colors(runs["algorithmID"])
	for column in (X_COLUMN, Y_COLUMN):
		runs[column] = pd.to_numeric(runs[column], errors="raise")
	skip = runs[[X_COLUMN, Y_COLUMN]].isna().any(axis=1)
	if "no_pair_returned" in runs:
		flags = runs["no_pair_returned"].astype("string").str.strip().str.lower()
		if flags.isna().any() or not flags.isin(["true", "false"]).all():
			raise ValueError("no_pair_returned must contain true or false")
		skip |= flags.eq("true")
	if skip.any():
		print(f"Skipping {skip.sum()} unsuccessful or incomplete runs", file=sys.stderr)
	runs = runs.loc[~skip].copy()
	if runs.empty:
		raise ValueError("No successful runs with pairness and centrality values")
	if not np.isfinite(runs[[X_COLUMN, Y_COLUMN]].to_numpy()).all():
		raise ValueError("Run metrics must be finite")
	if (runs[[X_COLUMN, Y_COLUMN]] < 0).any().any():
		raise ValueError("Run metrics must be nonnegative")
	return runs, colors


def plot_pairness_runs(summary_path, n_points=None, show_title=False):
	runs, colors = load_runs(summary_path, n_points)
	runs[Y_COLUMN] *= 100
	means = runs.groupby("algorithmID", sort=True)[[X_COLUMN, Y_COLUMN]].mean()
	positions, zero_position = logarithmic_positions(
		np.concatenate([runs[X_COLUMN].to_numpy(), means[X_COLUMN].to_numpy()])
	)
	runs["plot_x"] = positions[:len(runs)]
	means["plot_x"] = positions[len(runs):]
	fig, ax = plt.subplots()
	for algorithm, rows in runs.groupby("algorithmID", sort=True):
		color = colors[algorithm]
		ax.scatter(rows["plot_x"], rows[Y_COLUMN], s=25, color=color, alpha=0.3, label=algorithm)
		mean = means.loc[algorithm]
		ax.scatter(mean["plot_x"], mean[Y_COLUMN], s=120, color=color,
				   edgecolors="black", linewidths=1, zorder=3)
	ax.set_xscale("log")
	if show_title:
		ax.set_title("Pairness vs Centrality (All Runs)")
	ax.set_xlabel("Pairness rank percentile (%)")
	ax.set_ylabel(Y_LABEL)
	ax.grid(True, which="both", linestyle="--", alpha=0.4)
	place_legend(ax, ax.collections, "best", title="Algorithm")
	fig.canvas.draw()
	renderer = fig.canvas.get_renderer()
	label_boxes = []
	for algorithm, mean in means.iterrows():
		label = ax.annotate(algorithm, (mean["plot_x"], mean[Y_COLUMN]),
							xytext=(5, 5), textcoords="offset points")
		for dx, dy in ((5, 5), (5, -18), (-5, 5), (-5, -18),
					   (5, 20), (-5, 20), (5, -30), (-5, -30)):
			label.set_position((dx, dy))
			label.set_ha("left" if dx > 0 else "right")
			box = label.get_window_extent(renderer)
			if (ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1)
					and not any(box.overlaps(other) for other in label_boxes)):
				break
		label_boxes.append(box)
	if runs[X_COLUMN].eq(0).any():
		ax.text(0.02, 0.98, f"Zero values shown at {zero_position:.2g}",
				transform=ax.transAxes, va="top")
	return fig


def plot_pairness_density(summary_path, n_points=None, show_title=False):
	runs, colors = load_runs(summary_path, n_points)
	runs[Y_COLUMN] *= 100
	runs["plot_x"], zero_position = logarithmic_positions(runs[X_COLUMN].to_numpy())
	groups = list(runs.groupby("algorithmID", sort=True))
	ncols = min(3, len(groups))
	nrows = (len(groups) + ncols - 1) // ncols
	fig, axes = plt.subplots(nrows, ncols, squeeze=False, sharex=True, sharey=True,
							 figsize=(5 * ncols, 4 * nrows))
	for ax, (algorithm, rows) in zip(axes.flat, groups):
		color = colors[algorithm]
		light_color = tuple(0.65 + 0.35 * component for component in color[:3])
		cmap = LinearSegmentedColormap.from_list("algorithm_density", [light_color, color])
		hexes = ax.hexbin(rows["plot_x"], rows[Y_COLUMN], gridsize=30,
						  xscale="log", mincnt=1, cmap=cmap)
		fig.colorbar(hexes, ax=ax, label="Runs")
		ax.set_title(f"Algorithm {algorithm}")
		ax.set_xlabel("Pairness rank percentile (%)")
		ax.set_ylabel(Y_LABEL)
		ax.grid(True, which="both", linestyle="--", alpha=0.4)
		if rows[X_COLUMN].eq(0).any():
			ax.text(0.02, 0.98, f"Zero values shown at {zero_position:.2g}",
					transform=ax.transAxes, va="top")
	for ax in list(axes.flat)[len(groups):]:
		ax.set_visible(False)
	if show_title:
		fig.suptitle("Pairness vs Centrality Density (All Runs)")
	fig.tight_layout()
	return fig


def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--n-points", type=int, help="select the dataset point count")
	parser.add_argument("--show-title", action="store_true", help="show figure titles")
	args = parser.parse_args()
	name, _ = figure_dataset_name(HERE / "results" / "tables" / "summary_runs.csv", args.n_points)
	for plot, filename in (
		(plot_pairness_runs, f"pairness_runs_vs_centrality_{name}_r.png"),
		(plot_pairness_density, f"pairness_density_vs_centrality_{name}_r.png"),
	):
		fig = plot(HERE / "results" / "tables" / "summary_runs.csv", args.n_points, args.show_title)
		try:
			output = HERE / "results" / "figures" / filename
			output.parent.mkdir(parents=True, exist_ok=True)
			fig.savefig(output, dpi=300)
			print(f"Saved graph to {output}")
		finally:
			plt.close(fig)


if __name__ == "__main__":
	main()
