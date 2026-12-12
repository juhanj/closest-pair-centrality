#!/usr/bin/env python3
"""Plot pairness gap and distance rank versus centrality gap.

    python plot_pairness_vs_centrality.py
    python plot_pairness_vs_centrality.py --n-points 1000

Requires pandas and matplotlib. Saves gap and rank figures and their plotted
values to results/figures and results/tables, named by dataset or random point
count. Repeated-run figures end in _r. When the summary contains multiple point
counts, select one with --n-points. The legend moves outside if it overlaps a
plotted point. Algorithm 4 is omitted for repeated runs;
for a single run its individual pairs are read from summary_pairs.csv (or the
matching algorithm 4 result CSV) and checked against summary_runs.csv in the
summary's directory. The y axis is the centrality gap: the pair's mean distance to the
dataset median, as a percentage of the average point distance to that median.
Existing summaries need an experiment rerun to use the median center.
Rows with undefined plot values are excluded. The first and last Pareto-optimal
points are marked PO. The plotted values CSV retains full precision and pair
indices.
If the percentage gap is unavailable for every algorithm (for example, when
duplicate points make the closest distance zero), only the rank figure is saved.
Any existing gap figure and values CSV are left unchanged.
"""
import argparse
import colorsys
import hashlib
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
X_COLUMN = "pairness_closest_pair_gap_pct"
X_STD_COLUMN = "pairness_closest_pair_gap_pct_std"
X_Q25_COLUMN = "pairness_closest_pair_gap_pct_q25"
X_Q75_COLUMN = "pairness_closest_pair_gap_pct_q75"
RANK_COLUMN = "pairness_distance_rank_pct"
Y_COLUMN = "centrality_ratio_to_average"
Y_STD_COLUMN = "centrality_ratio_to_average_std"
Y_Q25_COLUMN = "centrality_ratio_to_average_q25"
Y_Q75_COLUMN = "centrality_ratio_to_average_q75"
TITLE = "Pairness Gap vs Centrality"
X_LABEL = "Pairness gap (%)"
Y_LABEL = "Centrality gap (%)"
DEFAULT_OUTPUT = HERE / "results" / "figures" / "pairness_vs_centrality.png"
ALGORITHM_MARKERS = {
	"1a": "o", "1b": "s", "1c": "^", "2": "D", "3": "v", "4": "P", "5": "X",
}
ALGORITHM_NAMES = {
	"1a": ("Top-k1", "Top-k filtering"),
	"1b": ("Top-k2", "Top-k (geom median)"),
	"1c": ("Top-G", "Top-k (graph)"),
	"2": ("1-opt", "Weighted 1-opt minimization"),
	"3": ("CC", "Centrality constrained"),
	"4": ("PO", "Pareto-optimal"),
	"5": ("Multia", "Proposed"),
}


class NoPairnessGapValues(ValueError):
	"""No percentage gaps are available, though centrality values exist."""


def algorithm_colors(algorithm_ids):
	"""Assign a stable colour to each ID independently of the other algorithms."""
	colors = {}
	for algorithm in set(algorithm_ids):
		digest = hashlib.sha1(algorithm.encode("utf-8")).digest()
		hue = int.from_bytes(digest[:8], "big") / 2**64
		colors[algorithm] = colorsys.hsv_to_rgb(hue, 0.85, 0.9)
	return colors


def algorithm_markers(algorithm_ids):
	"""Keep standard algorithms' markers stable and assign distinct extras."""
	algorithms = set(algorithm_ids)
	markers = {algorithm: ALGORITHM_MARKERS[algorithm] for algorithm in algorithms
			   if algorithm in ALGORITHM_MARKERS}
	extra_markers = ["<", ">", "h", "p", "*", "d", "8", "H"]
	for index, algorithm in enumerate(sorted(algorithms - markers.keys())):
		markers[algorithm] = extra_markers[index] if index < len(extra_markers) else (index + 3, 0, 0)
	return markers


def algorithm_legend_label(algorithm):
	short_name, description = ALGORITHM_NAMES.get(algorithm, (algorithm, algorithm))
	return f"{short_name}: {description[:1].upper()}{description[1:]}"


def position_labels(fig, ax, labels):
	fig.canvas.draw()
	renderer = fig.canvas.get_renderer()
	label_boxes = []
	for label in labels:
		for radius in range(1, 21):
			for dx, dy in ((5, 15 * radius - 10), (5, -15 * radius),
						   (-5, 15 * radius - 10), (-5, -15 * radius)):
				label.set_position((dx, dy))
				label.set_ha("left" if dx > 0 else "right")
				box = label.get_window_extent(renderer)
				if (ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1)
						and not any(box.overlaps(other) for other in label_boxes)):
					break
			else:
				continue
			break
		label_boxes.append(box)


def place_legend(ax, points, loc, handles=None, labels=None, **kwargs):
	if handles is None:
		handles, labels = ax.get_legend_handles_labels()
	legend = ax.legend(handles, labels, loc=loc, **kwargs)
	fig = ax.figure
	fig.tight_layout()
	fig.canvas.draw()
	renderer = fig.canvas.get_renderer()
	box = legend.get_window_extent(renderer)
	for artist in points:
		if isinstance(artist, Line2D):
			coordinates = artist.get_transform().transform(artist.get_xydata())
			radii = renderer.points_to_pixels((artist.get_markersize() + artist.get_markeredgewidth()) / 2)
		elif isinstance(artist, PathCollection):
			coordinates = artist.get_offset_transform().transform(np.ma.filled(artist.get_offsets(), np.nan))
			sizes = np.resize(artist.get_sizes(), len(coordinates))
			widths = np.resize(artist.get_linewidth(), len(coordinates))
			radii = renderer.points_to_pixels((np.sqrt(sizes) + widths) / 2)
		else:
			raise TypeError(f"Unsupported point artist: {type(artist).__name__}")
		overlap = ((coordinates[:, 0] + radii >= box.x0) & (coordinates[:, 0] - radii <= box.x1)
				   & (coordinates[:, 1] + radii >= box.y0) & (coordinates[:, 1] - radii <= box.y1))
		if np.any(overlap):
			width, height = fig.get_size_inches()
			fig.set_size_inches(width + box.width / fig.dpi + 0.3, height)
			ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1), **kwargs)
			fig.tight_layout()
			break


def select_point_count(summary, n_points):
	if n_points is not None:
		if "n_points" not in summary:
			raise ValueError("The summary has no n_points column")
		summary = summary[pd.to_numeric(summary["n_points"], errors="raise") == n_points].copy()
		if summary.empty:
			raise ValueError(f"No summary rows for n_points={n_points}")
	elif "n_points" in summary:
		counts = pd.to_numeric(summary["n_points"], errors="raise")
		if counts.isna().any() or counts.nunique() != 1:
			raise ValueError("Select one point count with --n-points")
	return summary


def figure_dataset_name(runs_path, n_points=None):
	runs = select_point_count(pd.read_csv(runs_path, dtype={"algorithmID": str, "dataset_id": str}), n_points)
	if runs.empty or runs[["algorithmID", "dataset_id", "n_points"]].isna().any().any():
		raise ValueError("The run summary must identify each algorithm, dataset, and point count")
	ids = runs["dataset_id"].unique()
	repeated = runs.groupby("algorithmID")["dataset_id"].nunique().gt(1).any()
	random_ids = [re.fullmatch(r"random-N(\d+)-S\d+", dataset_id) for dataset_id in ids]
	if all(match is not None for match in random_ids):
		count = int(pd.to_numeric(runs["n_points"], errors="raise").iloc[0])
		if any(match is None or int(match.group(1)) < count for match in random_ids):
			raise ValueError("Random dataset IDs cannot request fewer points than the dataset contains")
		name = f"random_N{count}"
	elif all(dataset_id.startswith("dataset_") for dataset_id in ids):
		names = [dataset_id[len("dataset_"):] for dataset_id in ids]
		if repeated:
			if not all(re.search(r"_run\d+$", name) for name in names):
				raise ValueError("Repeated dataset IDs must end in _run followed by a repeat number")
			names = [re.sub(r"_run\d+$", "", name) for name in names]
		if len(set(names)) != 1 or not re.fullmatch(r"[A-Za-z0-9_-]+", names[0]):
			raise ValueError("The run summary must contain one dataset per point count")
		name = names[0]
		if re.fullmatch(r"random_N\d+", name):
			name = name.replace("_", "%5F", 1)
		if name.endswith("_r"):
			name = name[:-2] + "%5Fr"
	else:
		raise ValueError("The run summary contains unrecognized or mixed dataset IDs")
	return name, repeated


def logarithmic_positions(x):
	"""Map zero to a visible position without changing the underlying values."""
	x = np.asarray(x)
	positive_x = x[x > 0]
	zero_position = positive_x.min() / 10 if positive_x.size else 1e-6
	if zero_position == 0:
		raise ValueError("Positive pairness values are too small to display zeros on a log axis")
	return np.where(x == 0, zero_position, x), zero_position


def load_algorithm4_pairs(summary_path, n_points, x_column):
	root = Path(summary_path).parent
	runs_path = root / "summary_runs.csv"
	pairs_path = root / "summary_pairs.csv"
	if not runs_path.is_file():
		raise FileNotFoundError(
			"Algorithm 4's individual pairs require summary_runs.csv beside the summary"
		)
	runs = select_point_count(pd.read_csv(runs_path, dtype={"algorithmID": str}), n_points)
	runs = runs.loc[runs["algorithmID"].eq("4")]
	if len(runs) != 1:
		raise ValueError("Expected exactly one algorithm 4 run in summary_runs.csv")
	run = runs.iloc[0]
	paths = [pairs_path] if pairs_path.is_file() else sorted(
		list(root.glob("alg_4_*.csv"))
		+ list((root / "alg_4" / "result").glob("alg_4_*.csv"))
		+ list((root.parent / "individual_algs" / "tables").glob("alg_4_*.csv"))
	)
	candidates = []
	for path in paths:
		data = pd.read_csv(path, dtype={"algorithmID": str})
		matching = data.loc[
			data["algorithmID"].eq("4")
			& data["dataset_id"].eq(run["dataset_id"])
			& data["n_points"].eq(run["n_points"])
			& data["seed"].eq(run["seed"])
		].copy()
		if not matching.empty:
			candidates.append(matching)
	if len(candidates) != 1:
		raise ValueError(
			"Expected one matching algorithm 4 pair dataset; "
			"rerun the experiment to generate summary_pairs.csv"
		)
	pairs = candidates[0]
	pairs = pairs.dropna(subset=["point1_index", "point2_index"])
	if len(pairs) != run["n_pairs"]:
		raise ValueError("Algorithm 4 pair rows do not match summary_runs.csv")
	pairs["label"] = ALGORITHM_NAMES["4"][0]
	for column in (x_column, Y_COLUMN):
		pairs[column] = pd.to_numeric(pairs[column], errors="raise")
		if column in run and not np.isclose(pairs[column].mean(), run[column], equal_nan=True):
			raise ValueError(f"Algorithm 4 pair {column} does not match summary_runs.csv")
	valid = np.isfinite(pairs[[x_column, Y_COLUMN]].to_numpy()).all(axis=1)
	if not valid.all():
		print(f"Skipping {(~valid).sum()} algorithm 4 pairs with undefined plot values", file=sys.stderr)
	pairs = pairs.loc[valid].copy()
	if (pairs[[x_column, Y_COLUMN]] < 0).any().any():
		raise ValueError("Plot metrics must be nonnegative")
	return pairs


def plot_pairness_vs_centrality(summary_path, n_points=None, x_column=X_COLUMN, show_title=False):
	if x_column not in (X_COLUMN, RANK_COLUMN):
		raise ValueError(f"Unsupported pairness metric: {x_column}")
	x_std_column = f"{x_column}_std"
	x_q25_column = f"{x_column}_q25"
	x_q75_column = f"{x_column}_q75"
	summary = pd.read_csv(summary_path, dtype={"algorithmID": str})
	if summary.empty:
		raise ValueError("The summary contains no data")
	if ("centrality_center_definition" not in summary
			or not summary["centrality_center_definition"].eq("median_center_v1").all()):
		print("Warning: summary may use older centrality centers; rerun the experiment for median-center metrics",
			  file=sys.stderr)

	summary = select_point_count(summary, n_points)
	if x_column not in summary and f"{x_column}_mean" in summary:
		summary[x_column] = summary[f"{x_column}_mean"]
	if x_std_column not in summary:
		summary[x_std_column] = 0.0

	if Y_COLUMN not in summary and "centrality_ratio_to_average_mean" in summary:
		summary[Y_COLUMN] = summary["centrality_ratio_to_average_mean"]
	if Y_COLUMN not in summary and "centrality_normalized" in summary:
		summary[Y_COLUMN] = summary["centrality_normalized"]
	if Y_COLUMN not in summary and "centrality_normalized_mean" in summary:
		summary[Y_COLUMN] = summary["centrality_normalized_mean"]
	if Y_STD_COLUMN not in summary and "centrality_normalized_std" in summary:
		summary[Y_STD_COLUMN] = summary["centrality_normalized_std"]
	if Y_STD_COLUMN not in summary:
		summary[Y_STD_COLUMN] = 0.0

	if x_q25_column not in summary:
		summary[x_q25_column] = np.nan
	if x_q75_column not in summary:
		summary[x_q75_column] = np.nan
	if Y_Q25_COLUMN not in summary:
		summary[Y_Q25_COLUMN] = np.nan
	if Y_Q75_COLUMN not in summary:
		summary[Y_Q75_COLUMN] = np.nan

	columns = [
		"algorithmID",
		x_column,
		x_std_column,
		x_q25_column,
		x_q75_column,
		Y_COLUMN,
		Y_STD_COLUMN,
		Y_Q25_COLUMN,
		Y_Q75_COLUMN,
	]
	missing_columns = [column for column in columns if column not in summary]
	if missing_columns:
		raise ValueError(f"Missing summary columns: {', '.join(missing_columns)}")
	summary = summary.copy()
	summary["algorithmID"] = summary["algorithmID"].astype(str)
	for column in columns[1:]:
		summary[column] = pd.to_numeric(summary[column], errors="coerce")

	# With one run, sample std is undefined (NaN); draw zero-width error bars instead.
	summary[x_std_column] = summary[x_std_column].fillna(0.0)
	summary[Y_STD_COLUMN] = summary[Y_STD_COLUMN].fillna(0.0)

	valid_rows = (
		~summary["algorithmID"].str.strip().eq("")
		& summary[[x_column, Y_COLUMN]].notna().all(axis=1)
		& np.isfinite(summary[[x_column, Y_COLUMN]].to_numpy()).all(axis=1)
	)
	if (~valid_rows).any():
		print(f"Skipping {(~valid_rows).sum()} summary rows with undefined plot values", file=sys.stderr)
	if (x_column == X_COLUMN and summary[x_column].isna().all()
			and np.isfinite(summary[Y_COLUMN].to_numpy()).any()):
		raise NoPairnessGapValues(
			"Percentage pairness gaps are undefined for every row; this can happen "
			"when the closest-pair distance is zero."
		)
	summary = summary.loc[valid_rows].copy()
	if summary.empty:
		raise ValueError("The summary contains no valid rows for plotting")
	if summary["algorithmID"].duplicated().any():
		raise ValueError("The summary must contain one row per algorithm")
	if (summary[columns[1:]] < 0).any().any():
		raise ValueError("Plot metrics must be nonnegative")

	summary["label"] = summary["algorithmID"].map(
		lambda algorithm: ALGORITHM_NAMES.get(algorithm, (algorithm, algorithm))[0]
	)
	summary["point1_index"] = np.nan
	summary["point2_index"] = np.nan
	if summary["algorithmID"].eq("4").any():
		if "runs" not in summary:
			raise ValueError("Algorithm 4 requires the runs column to identify repeated experiments")
		runs = pd.to_numeric(summary.loc[summary["algorithmID"].eq("4"), "runs"], errors="raise")
		if runs.isna().any() or (runs < 1).any():
			raise ValueError("Algorithm 4 must have a positive run count")
		summary = summary.loc[~summary["algorithmID"].eq("4")].copy()
		if runs.iloc[0] == 1:
			pairs = load_algorithm4_pairs(summary_path, n_points, x_column)
			for column in (x_std_column, Y_STD_COLUMN):
				pairs[column] = 0.0
			for column in (x_q25_column, x_q75_column, Y_Q25_COLUMN, Y_Q75_COLUMN):
				pairs[column] = np.nan
			summary = pd.concat([summary, pairs], ignore_index=True)
	if summary.empty:
		raise ValueError("No algorithms remain to plot after excluding repeated algorithm 4 runs")

	x = summary[x_column].to_numpy()
	x_std = summary[x_std_column].to_numpy()
	x_q25 = summary[x_q25_column].to_numpy()
	x_q75 = summary[x_q75_column].to_numpy()
	y = summary[Y_COLUMN].to_numpy() * 100
	y_std = summary[Y_STD_COLUMN].to_numpy() * 100
	y_q25 = summary[Y_Q25_COLUMN].to_numpy() * 100
	y_q75 = summary[Y_Q75_COLUMN].to_numpy() * 100

	x_lower = np.where(np.isfinite(x_q25), np.maximum(0.0, x - x_q25), x_std)
	x_upper = np.where(np.isfinite(x_q75), np.maximum(0.0, x_q75 - x), x_std)
	y_lower = np.where(np.isfinite(y_q25), np.maximum(0.0, y - y_q25), y_std)
	y_upper = np.where(np.isfinite(y_q75), np.maximum(0.0, y_q75 - y), y_std)

	colors = algorithm_colors(summary["algorithmID"])
	markers = algorithm_markers(summary["algorithmID"])
	fig, ax = plt.subplots(figsize=(10, 8))
	labels = []
	handles = []
	algorithm_ids = summary["algorithmID"].drop_duplicates().tolist()
	if "4" in algorithm_ids:
		pareto_indices = np.flatnonzero(summary["algorithmID"].eq("4").to_numpy())
		pareto_order = pareto_indices[np.lexsort((y[pareto_indices], x[pareto_indices]))]
		label_column = summary.columns.get_loc("label")
		summary.iloc[pareto_indices, label_column] = ""
		summary.iloc[pareto_order[[0, -1]], label_column] = "PO"
		ax.plot(x[pareto_order], y[pareto_order], linestyle="--",
				color=colors["4"], linewidth=1.5, zorder=1)
	for index, (_, row) in enumerate(summary.iterrows()):
		color = colors[row["algorithmID"]]
		ax.errorbar(
			x[index],
			y[index],
			xerr=np.array([[x_lower[index]], [x_upper[index]]]),
			yerr=np.array([[y_lower[index]], [y_upper[index]]]),
			fmt="none",
			ecolor=color,
			elinewidth=1.0,
			capsize=3,
			alpha=0.9,
		)
		handles.append(ax.scatter(x[index], y[index], color=color, s=80, zorder=3,
								  marker=markers[row["algorithmID"]]))
		if row["label"]:
			labels.append(ax.annotate(row["label"], (x[index], y[index]),
									  xytext=(5, 5), textcoords="offset points", fontsize=16))
	if show_title:
		ax.set_title(TITLE if x_column == X_COLUMN else "Pairness Rank vs Centrality", fontsize=16)
	ax.set_xlabel(X_LABEL if x_column == X_COLUMN else "Pairness distance rank (%)", fontsize=16)
	ax.set_ylabel(Y_LABEL, fontsize=16)
	ax.tick_params(axis="both", labelsize=16)
	ax.set_xlim(left=0)
	ax.grid(True, which="both", linestyle="--", alpha=0.4)
	legend_handles = []
	legend_labels = []
	for algorithm in algorithm_ids:
		legend_handles.append(Line2D(
			[], [], color=colors[algorithm], marker=markers[algorithm],
			linestyle="--" if algorithm == "4" else "none",
			linewidth=1.5, markersize=9,
		))
		legend_labels.append(algorithm_legend_label(algorithm))
	place_legend(ax, handles, "upper right", legend_handles, legend_labels, prop={"size": 16})
	position_labels(fig, ax, labels)
	fig.plot_values = summary[["algorithmID", "label", "point1_index", "point2_index", x_column, x_std_column, x_q25_column, x_q75_column, Y_COLUMN, Y_STD_COLUMN, Y_Q25_COLUMN, Y_Q75_COLUMN]].copy()
	y_columns = [Y_COLUMN, Y_STD_COLUMN, Y_Q25_COLUMN, Y_Q75_COLUMN]
	fig.plot_values[y_columns] *= 100
	fig.plot_values.rename(columns={column: column.replace(Y_COLUMN, "centrality_gap_pct") for column in y_columns}, inplace=True)
	fig.plot_values["x_error_lower"] = x_lower
	fig.plot_values["x_error_upper"] = x_upper
	fig.plot_values["y_error_lower"] = y_lower
	fig.plot_values["y_error_upper"] = y_upper
	fig.x_column = x_column
	return fig


def write_plot_values_csv(plot_values, output_path, x_column=X_COLUMN):
	plot_values = plot_values.copy()
	x_name = "x_pairness_gap_pct" if x_column == X_COLUMN else "x_pairness_distance_rank_pct"
	plot_values.rename(columns={
		x_column: x_name,
		f"{x_column}_std": f"{x_name}_std",
		f"{x_column}_q25": f"{x_name}_q25",
		f"{x_column}_q75": f"{x_name}_q75",
		"centrality_gap_pct": "y_centrality_gap_pct",
		"centrality_gap_pct_std": "y_centrality_gap_pct_std",
		"centrality_gap_pct_q25": "y_centrality_gap_pct_q25",
		"centrality_gap_pct_q75": "y_centrality_gap_pct_q75",
	}, inplace=True)
	plot_values[f"{x_name}_lower"] = (
		plot_values[x_name] - plot_values["x_error_lower"]
	)
	plot_values[f"{x_name}_upper"] = (
		plot_values[x_name] + plot_values["x_error_upper"]
	)
	plot_values["y_centrality_gap_pct_lower"] = (
		plot_values["y_centrality_gap_pct"] - plot_values["y_error_lower"]
	)
	plot_values["y_centrality_gap_pct_upper"] = (
		plot_values["y_centrality_gap_pct"] + plot_values["y_error_upper"]
	)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	plot_values.to_csv(output_path, index=False)


def save_plots(summary_path, n_points=None, output_path=DEFAULT_OUTPUT, tables_dir=HERE / "results" / "tables", show_title=False):
	rank_stem = output_path.stem.replace("pairness_vs_centrality", "pairness_rank_vs_centrality", 1)
	if rank_stem == output_path.stem:
		rank_stem = f"pairness_rank_{rank_stem}"
	for x_column, output in (
		(X_COLUMN, output_path),
		(RANK_COLUMN, output_path.with_name(f"{rank_stem}{output_path.suffix}")),
	):
		try:
			fig = plot_pairness_vs_centrality(summary_path, n_points, x_column, show_title)
		except NoPairnessGapValues as error:
			print(f"Warning: {error} Skipping {output} and its values CSV; "
				  "existing files are unchanged. Trying the rank figure.", file=sys.stderr)
			continue
		try:
			output.parent.mkdir(parents=True, exist_ok=True)
			fig.savefig(output, dpi=300)
			debug_csv = tables_dir / f"{output.stem}_values_figure.csv"
			write_plot_values_csv(fig.plot_values, debug_csv, x_column)
			print(f"Saved graph to {output}")
			print(f"Saved plotted values to {debug_csv}")
		finally:
			plt.close(fig)


def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--n-points", type=int, help="select the dataset point count")
	parser.add_argument("--show-title", action="store_true", help="show figure titles")
	args = parser.parse_args()
	name, repeated = figure_dataset_name(HERE / "results" / "tables" / "summary_runs.csv", args.n_points)
	suffix = f"_{name}{'_r' if repeated else ''}"
	save_plots(HERE / "results" / "tables" / "summary-stats.csv", args.n_points,
			   HERE / "results" / "figures" / f"pairness_vs_centrality{suffix}.png",
			   HERE / "results" / "tables", args.show_title)


if __name__ == "__main__":
	main()
