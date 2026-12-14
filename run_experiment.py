#!/usr/bin/env python3
"""Run MATLAB algorithms on random 2-D data or a numeric dataset, and compute metrics.

Examples
	python run_experiment.py --n 500
	python run_experiment.py --n 100 1000 --step 100 --repeats 5
	python run_experiment.py --dataset /path/to/points.txt

Dataset files have one point per row and one numeric coordinate per column, with
no header. Text files are whitespace-delimited; CSV files are comma-delimited.
Every column is used as a coordinate, with no scaling or label removal. Otherwise,
provide a file path. Duplicate points are removed before the
algorithms run, keeping their first occurrence; a warning reports removals.
At least two distinct points must remain. The original file is not changed.

Random datasets use distinct 32-bit seeds generated anew on each invocation. The
seed is included in each dataset ID and algorithm log. Figures connect returned
pairs with dashed lines. They plot the first two coordinates for higher-dimensional
data, and plot 1-D data against a zero-valued second coordinate.

Each per-algorithm CSV has one row per returned pair. If an algorithm returns no
pair, the CSV has one row with empty pair indices, undefined numeric pair and
centrality metrics, and a false closest-pair flag; the dataset's closest-pair
distance and run time are still recorded. Point indices are 1-based row numbers
in the deduplicated dataset, not necessarily in the original file. runtime_s is
repeated on each pair row (or the no-pair row).

The centrality center is the coordinate-wise median of all dataset points, the
same for every algorithm. It is used only for these metrics and the figures;
algorithms may use their own centrality measures internally. Rerun the
experiment to update previously generated results and plots.

Metrics for each returned pair:
	pairness_pair_distance
		Euclidean distance between the selected points.
	pairness_closest_pair_distance
		Minimum Euclidean distance among all distinct dataset-point pairs.
	pairness_closest_pair_gap_pct
		100 * (selected-pair distance - closest-pair distance) /
		closest-pair distance. Undefined (NaN) if the closest distance is zero.
		Tells you how much farther apart the selected pair is than the closest 
		pair in the dataset, expressed as a percentage of that closest distance.
		A generic name is relative gap (%), or the relative optimality gap.
		Here, it's the selected pair's percentage excess over the minimum distance.
	pairness_distance_rank_pct
		100 * the fraction of all distinct point pairs strictly shorter than
		the selected pair. Equal-distance ties have the same rank. Calculated
		only with --with-ranks; otherwise this column is NaN.
	pairness_is_closest_pair
		True when the gap is less than 1e-9 percentage points. If the closest
		distance is zero, true only when the selected distance is also zero.
		This tests pair distance only, not a combined pairness-centrality optimum.
	centrality_mean_distance_to_center
		Mean of the selected points' Euclidean distances to the median center,
		using all coordinates.
	centrality_ratio_to_average
		centrality_mean_distance_to_center divided by the mean distance of all
		dataset points to the median center. Lower values indicate a pair closer
		to the center; undefined (NaN) if the mean distance is zero.

Summaries:
	summary_runs.csv has one row per algorithm and dataset run. algorithmID,
		dataset_id, n_points, and seed identify the algorithm, data, point
		count, and random seed (or custom-data repeat number).
		centrality_center_definition identifies the center calculation used for
		the centrality metrics. n_pairs is the
		number of returned pairs. The gap, distance-rank, and centrality-ratio
		columns are means across that run's returned pairs (undefined values are
		ignored); they are NaN if there are no defined pair values. The closest-
		pair flag (pairness_found_closest_pair) is true if any returned pair
		meets the criterion above. runtime_s is run time in seconds, and
		no_pair_returned indicates that no pair was returned.
	summary-stats.csv groups those run rows by algorithmID and n_points.
		runs counts all runs, including runs with no pair. no_pair_rate and
		pairness_closest_pair_hit_rate are fractions of all runs. For each of
		the three pair/centrality metrics, _mean, _median, _q25, and _q75 are
		the per-run statistic and quartiles across run-level averages, ignoring
		undefined values; _std is their sample standard deviation. The column
		without a suffix is the preferred value: median if runs > 1, otherwise
		mean. runtime_ms_mean and runtime_ms_std are the mean and sample standard
		deviation of run times converted to milliseconds.
	summary_pairs.csv contains all pair rows from the latest experiment, for use
		by the pairness/centrality plotter.

After the experiment, pairness gap figures and their values CSVs are generated
automatically. Filenames include the dataset name (e.g.
_wine) or _random_N<point count>, and add _r for repeated runs. Single-run and
repeated-run figures coexist; rerunning the same dataset and mode overwrites
its figures regardless of the algorithms selected. If the percentage gap is
undefined, the figure is skipped and older gap files are not removed.
For rank figures, run the experiment with --with-ranks (this can use substantial
memory), then run python plot_rank_figures.py separately before another
experiment overwrites the summaries. An N range also generates
linear and logarithmic runtime figures. Use --show-title to show figure titles.

Run `python plot_runtimes.py` to replot the latest N range, with linear and
logarithmic Y axes (requires matplotlib). A later single-size or dataset run
does not overwrite the saved range summary.

Output (this directory):
	results/individual_algs/tables/alg_<a>_<source>.csv  runs for the source (overwritten)
	results/individual_algs/alg_<a>/log/alg_<a>.log       append-only log per algorithm
	results/individual_algs/figures/alg_<a>_result_figure.png  last dataset (overwritten)
	results/tables/summary_runs.csv                  latest per-run summary (overwritten)
	results/tables/summary-stats.csv                 latest statistics summary (overwritten)
	results/tables/summary-stats-range.csv           latest N-range statistics (overwritten by the next range)
	results/tables/summary_pairs.csv                 latest per-pair data (overwritten)
	results/tables/*_values_figure.csv               values used in figures
"""
import argparse
from dataclasses import dataclass
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

HERE = Path(__file__).resolve().parent
ALL_ALGS = ["1a", "1b", "1c", "2", "3", "4", "5"]

CLOSEST_PAIR_GAP_TOLERANCE_PCT = 1e-9
CENTRALITY_CENTER_DEFINITION = "median_center_v1"

def main():

	args = parse_cli_arguments()

	# If there is a range of N, build the list of point counts to generate datasets for.
	point_counts = build_point_counts(args) if args.dataset is None else []
	custom_dataset_path = args.dataset
	if custom_dataset_path is not None and not custom_dataset_path.exists():
		raise FileNotFoundError(f"dataset not found: {custom_dataset_path}")

	timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
	temp_results_dir = HERE / "results" / f".raw_{timestamp}"
	temp_results_dir.mkdir(parents=True)

	try:
		datasets = generate_datasets(point_counts, args)

		run_matlab(
			datasets,
			temp_results_dir,
			timestamp,
			args.algs,
			custom_dataset_path,
			args.show_title,
		)
		dataset_metrics = compute_reference_metrics(datasets, temp_results_dir, args.with_ranks)

		all_results = build_algorithm_results(args, dataset_metrics, temp_results_dir)

		tables_dir = HERE / "results" / "tables"
		summary_path = tables_dir / "summary-stats.csv"
		range_summary_path = tables_dir / "summary-stats-range.csv"
		if summary_path.is_file() and not range_summary_path.exists():
			previous_counts = pd.read_csv(summary_path, usecols=["n_points"])["n_points"]
			if previous_counts.nunique() > 1:
				shutil.copyfile(summary_path, range_summary_path)
		create_summaries(all_results)
		if args.n is not None and len(args.n) == 2:
			shutil.copyfile(summary_path, range_summary_path)
	finally:
		if temp_results_dir.exists():
			shutil.rmtree(temp_results_dir)

	from plot_pairness_vs_centrality import figure_dataset_name, save_plots

	counts = sorted({info["n_points"] for info in dataset_metrics.values()})
	figures_dir = HERE / "results" / "figures"
	tables_dir = HERE / "results" / "tables"
	for count in counts:
		name, repeated = figure_dataset_name(tables_dir / "summary_runs.csv", count)
		suffix = f"_{name}{'_r' if repeated else ''}"
		save_plots(
			tables_dir / "summary-stats.csv",
			n_points=count,
			output_path=figures_dir / f"pairness_vs_centrality{suffix}.png",
			tables_dir=tables_dir,
			show_title=args.show_title,
		)
	if args.n is not None and len(args.n) == 2:
		from plot_runtimes import save_plots as save_runtime_plots
		save_runtime_plots(range_summary_path, figures_dir / "runtimes.png", args.show_title)

# 
# HELPER FUNCTIONS
# 

@dataclass
class DatasetRun:
	dataset_id: str
	n_points: int
	seed: int


def parse_cli_arguments():
	parser = argparse.ArgumentParser(
		description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter,
	)

	parser.add_argument(
		"--n",
		type=int,
		nargs="+",
		metavar="N",
		help="number of points; one value, or MIN MAX for a range (defaults to 20 if --dataset is not used)",
	)

	parser.add_argument(
		"--dataset",
		type=Path,
		help="path to a .txt or .csv file",
	)

	parser.add_argument(
		"--step",
		type=int,
		default=100,
		help="step for an N range (default 100)",
	)

	parser.add_argument(
		"--repeats",
		type=int,
		default=1,
		help="datasets per N (default 1)",
	)

	parser.add_argument(
		"--algs",
		nargs="+",
		default=ALL_ALGS,
		choices=ALL_ALGS
	)
	parser.add_argument("--show-title", action="store_true", help="show figure titles")
	parser.add_argument("--with-ranks", action="store_true",
						help="calculate distance ranks for later plotting (memory intensive)")

	args = parser.parse_args()
	if args.n is None and args.dataset is None:
		args.n = [20]
	if args.n is not None and args.dataset is not None:
		parser.error("specify either --n for random data or --dataset for a custom dataset")
	if args.repeats < 1:
		parser.error("--repeats must be at least 1")
	if args.n is not None:
		if len(args.n) not in (1, 2) or any(n < 2 for n in args.n):
			parser.error("--n takes one or two values, each at least 2")
		if args.step < 1 or (len(args.n) == 2 and args.n[0] > args.n[1]):
			parser.error("--step must be positive and the N range must be ascending")
	return args


def build_point_counts(args):
	if len(args.n) == 1:
		return [args.n[0]]

	if len(args.n) == 2:
		return list(range(args.n[0], args.n[1] + 1, args.step))

	raise ValueError("--n takes one value or MIN MAX")


def dataset_source(args):
	if args.dataset is None:
		return "random_data"
	name = re.sub(r"[^A-Za-z0-9_-]+", "_", args.dataset.stem).strip("_")
	if not name:
		raise ValueError("dataset name must contain letters or digits")
	return f"dataset_{name}"

def generate_datasets(
	point_counts,
	args,
):
	datasets = []

	if args.dataset is not None:
		source = dataset_source(args)
		for repeat in range(args.repeats):
			dataset_id = source if args.repeats == 1 else f"{source}_run{repeat}"
			datasets.append(DatasetRun(dataset_id, 0, repeat))
		return datasets

	seed_generator = np.random.default_rng()
	used_seeds = set()
	for n_points in point_counts:
		for _ in range(args.repeats):
			seed = int(seed_generator.integers(0, 2**32, dtype=np.uint32))
			while seed in used_seeds:
				seed = int(seed_generator.integers(0, 2**32, dtype=np.uint32))
			used_seeds.add(seed)
			dataset_id = f"random-N{n_points}-S{seed}"
			datasets.append(DatasetRun(dataset_id, n_points, seed))

	return datasets


def run_matlab(datasets, temp_results_dir, timestamp, algorithms, custom_dataset_path=None, show_title=False):

	def matlab_string(value):
		return str(value).replace("'", "''")

	def matlab_cellstr(values):
		return "{" + ",".join(f"'{matlab_string(v)}'" for v in values) + "}"

	def matlab_numeric_row(values):
		return "[" + " ".join(str(int(v)) for v in values) + "]"

	matlab_algorithms = (
		"{"
		+ ",".join(f"'{alg}'" for alg in algorithms)
		+ "}"
	)
	matlab_dataset_ids = matlab_cellstr([dataset.dataset_id for dataset in datasets])
	matlab_point_counts = matlab_numeric_row([dataset.n_points for dataset in datasets])
	matlab_seeds = matlab_numeric_row([dataset.seed for dataset in datasets])
	dataset_mode = "custom" if custom_dataset_path is not None else "random"
	custom_dataset_arg = (
		f"'{matlab_string(custom_dataset_path)}'"
		if custom_dataset_path is not None
		else "''"
	)

	matlab_command = (
		f"run_algorithm("
		f"'{matlab_string(HERE / 'results' / 'individual_algs')}',"
		f"'{matlab_string(temp_results_dir)}',"
		f"'{timestamp}',"
		f"{matlab_algorithms},"
		f"'{dataset_mode}',"
		f"{matlab_dataset_ids},"
		f"{matlab_point_counts},"
		f"{matlab_seeds},"
		f"{custom_dataset_arg},"
		f"{'true' if show_title else 'false'})"
	)

	batch_script = temp_results_dir / "run_matlab_batch.m"
	batch_script.write_text(matlab_command + ";\n", encoding="utf-8")
	batch_command = f"addpath('{matlab_string(HERE)}');run('{matlab_string(batch_script)}')"
	subprocess.run(
		["matlab", "-batch", batch_command],
		cwd=HERE,
		check=True,
	)


def compute_reference_metrics(datasets, temp_results_dir, with_ranks=False):

	reference_metrics = {}
	dataset_dir = temp_results_dir / "datasets"

	for dataset in datasets:
		dataset_path = dataset_dir / f"{dataset.dataset_id}.csv"
		points = np.loadtxt(dataset_path, delimiter=",", ndmin=2)
		if points.shape[0] < 2 or points.shape[1] < 1 or not np.isfinite(points).all():
			raise ValueError(f"dataset must contain at least two finite numeric points: {dataset_path}")

		center = np.median(points, axis=0)
		reference_metrics[dataset.dataset_id] = {
			"points": points,
			"center": center,
			"mean_radius": np.linalg.norm(points - center, axis=1).mean(),
			"n_points": int(points.shape[0]),
			"seed": dataset.seed,
			"closest_pair_distance":
				cKDTree(points)
				.query(points, k=2)[0][:, 1]
				.min(),
		}
		if with_ranks:
			reference_metrics[dataset.dataset_id]["sorted_distances"] = np.sort(pdist(points))

	return reference_metrics

def build_algorithm_results ( args, dataset_metrics, temp_results_dir ):
	pd_dframes = []

	for algorithm_id in args.algs:

		raw_results = pd.read_csv(
			temp_results_dir / f"raw_{algorithm_id}.csv"
		)

		rows = []
		for result_row in raw_results.itertuples():
			dataset_info = dataset_metrics[result_row.dataset_id]

			row = {
				"algorithmID": algorithm_id,
				"dataset_id": result_row.dataset_id,
				"n_points": dataset_info["n_points"],
				"seed": dataset_info["seed"],
				"point1_index": np.nan,
				"point2_index": np.nan,
				"pairness_pair_distance": np.nan,
				"pairness_closest_pair_distance": dataset_info["closest_pair_distance"],
				"pairness_closest_pair_gap_pct": np.nan,
				"pairness_distance_rank_pct": np.nan,
				"pairness_is_closest_pair": False,
				"centrality_mean_distance_to_center": np.nan,
				"centrality_ratio_to_average": np.nan,
				"centrality_center_definition": CENTRALITY_CENTER_DEFINITION,
				"runtime_s": result_row.runtime_s,
			}

			if not np.isnan(result_row.point1_index): # type: ignore
				
				row.update(
					compute_pair_metrics(
						int(result_row.point1_index),  # type: ignore[arg-type]
						int(result_row.point2_index),  # type: ignore[arg-type]
						dataset_info,
					)
				)

			rows.append(row)

		df = pd.DataFrame(rows)

		results_dir = HERE / "results" / "individual_algs" / "tables"

		results_dir.mkdir(
			parents=True,
			exist_ok=True,
		)

		df.to_csv(
			results_dir / f"alg_{algorithm_id}_{dataset_source(args)}.csv",
			index=False,
		)

		pd_dframes.append(df)

	return pd_dframes

def compute_pair_metrics(point1_index, point2_index, dataset_info):
	points = dataset_info["points"]

	p = points[point1_index - 1]
	q = points[point2_index - 1]

	pairness_pair_distance = np.linalg.norm(p - q)

	centrality_mean_distance_to_center = (
		np.linalg.norm(p - dataset_info["center"])
		+ np.linalg.norm(q - dataset_info["center"])
	) / 2

	sorted_distances = dataset_info.get("sorted_distances")
	pairness_distance_rank_pct = (
		100 * np.searchsorted(sorted_distances, pairness_pair_distance, side="left") / len(sorted_distances)
		if sorted_distances is not None else np.nan
	)

	closest_pair_distance = dataset_info["closest_pair_distance"]
	pairness_closest_pair_gap_pct = (
		100 * (pairness_pair_distance - closest_pair_distance) / closest_pair_distance
		if closest_pair_distance > 0 else np.nan
	)

	return {
		"point1_index": point1_index,
		"point2_index": point2_index,
		"pairness_pair_distance": pairness_pair_distance,
		"pairness_closest_pair_gap_pct": pairness_closest_pair_gap_pct,
		"pairness_is_closest_pair": (
			pairness_closest_pair_gap_pct < CLOSEST_PAIR_GAP_TOLERANCE_PCT if closest_pair_distance > 0
			else pairness_pair_distance == 0
		),
		"pairness_distance_rank_pct": pairness_distance_rank_pct,
		"centrality_mean_distance_to_center": centrality_mean_distance_to_center,
		"centrality_ratio_to_average":
			centrality_mean_distance_to_center / dataset_info["mean_radius"] if dataset_info["mean_radius"] > 0 else np.nan,
	}

def create_summaries( frames ):
	all_results = pd.concat(frames, ignore_index=True)
	results_dir = HERE / "results" / "tables"
	results_dir.mkdir(parents=True, exist_ok=True)
	all_results.to_csv(results_dir / "summary_pairs.csv", index=False)
	# Per run: algorithms returning several pairs (4) are averaged over their pairs;
	# The closest-pair flag is true if ANY returned pair meets the criterion.
	runs_df = all_results.groupby(["algorithmID", "dataset_id", "n_points", "seed"], sort=False).agg(
		n_pairs=("point1_index", "count"),
		pairness_closest_pair_gap_pct=("pairness_closest_pair_gap_pct", "mean"),
		pairness_distance_rank_pct=("pairness_distance_rank_pct", "mean"),
		centrality_ratio_to_average=("centrality_ratio_to_average", "mean"),
		pairness_found_closest_pair=("pairness_is_closest_pair", "any"),
		runtime_s=("runtime_s", "first")).reset_index()
	runs_df["no_pair_returned"] = runs_df["n_pairs"] == 0
	runs_df["centrality_center_definition"] = CENTRALITY_CENTER_DEFINITION
	runs_df["pairness_found_closest_pair"] = runs_df["pairness_found_closest_pair"].fillna(False).astype(bool)
	runs_df.to_csv(results_dir / "summary_runs.csv", index=False)

	summary_stats = runs_df.groupby(["algorithmID", "n_points"], sort=False).agg(
		runs=("seed", "count"), 
		no_pair_rate=("no_pair_returned", "mean"),
		pairness_closest_pair_hit_rate=("pairness_found_closest_pair", "mean"),
		pairness_closest_pair_gap_pct_mean=("pairness_closest_pair_gap_pct", "mean"),
		pairness_closest_pair_gap_pct_median=("pairness_closest_pair_gap_pct", "median"),
		pairness_closest_pair_gap_pct_q25=("pairness_closest_pair_gap_pct", lambda s: s.quantile(0.25)),
		pairness_closest_pair_gap_pct_q75=("pairness_closest_pair_gap_pct", lambda s: s.quantile(0.75)),
		pairness_closest_pair_gap_pct_std=("pairness_closest_pair_gap_pct", "std"),
		pairness_distance_rank_pct_mean=("pairness_distance_rank_pct", "mean"),
		pairness_distance_rank_pct_median=("pairness_distance_rank_pct", "median"),
		pairness_distance_rank_pct_q25=("pairness_distance_rank_pct", lambda s: s.quantile(0.25)),
		pairness_distance_rank_pct_q75=("pairness_distance_rank_pct", lambda s: s.quantile(0.75)),
		pairness_distance_rank_pct_std=("pairness_distance_rank_pct", "std"),
		centrality_ratio_to_average_mean=("centrality_ratio_to_average", "mean"),
		centrality_ratio_to_average_median=("centrality_ratio_to_average", "median"),
		centrality_ratio_to_average_q25=("centrality_ratio_to_average", lambda s: s.quantile(0.25)),
		centrality_ratio_to_average_q75=("centrality_ratio_to_average", lambda s: s.quantile(0.75)),
		centrality_ratio_to_average_std=("centrality_ratio_to_average", "std"),
		runtime_ms_mean=("runtime_s", lambda s: 1000 * s.mean()),
		runtime_ms_std=("runtime_s", lambda s: 1000 * s.std())).reset_index()

	multiple_runs = summary_stats["runs"] > 1
	summary_stats["pairness_closest_pair_gap_pct"] = np.where(
		multiple_runs,
		summary_stats["pairness_closest_pair_gap_pct_median"],
		summary_stats["pairness_closest_pair_gap_pct_mean"],
	)
	summary_stats["pairness_distance_rank_pct"] = np.where(
		multiple_runs,
		summary_stats["pairness_distance_rank_pct_median"],
		summary_stats["pairness_distance_rank_pct_mean"],
	)
	summary_stats["centrality_ratio_to_average"] = np.where(
		multiple_runs,
		summary_stats["centrality_ratio_to_average_median"],
		summary_stats["centrality_ratio_to_average_mean"],
	)
	summary_stats["centrality_center_definition"] = CENTRALITY_CENTER_DEFINITION
	summary_stats.to_csv(results_dir / "summary-stats.csv", index=False)



if __name__ == "__main__":
	main()