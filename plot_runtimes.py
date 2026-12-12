#!/usr/bin/env python3
"""Plot mean runtimes from an experiment summary.

Examples:
    python plot_runtimes.py

Requires pandas and matplotlib. Reads results/tables/summary-stats-range.csv
and writes results/figures/runtimes.png and runtimes_log.png next to this script.
If no range summary was saved, a previous multi-size summary can still be used.
The linear graph uses seconds; the logarithmic graph uses milliseconds and
requires positive mean runtimes. The legend moves outside if it covers a point.
"""
import argparse
from decimal import Decimal
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.text import Annotation
from matplotlib.ticker import FuncFormatter
import pandas as pd

from plot_pairness_vs_centrality import (
	algorithm_colors, algorithm_legend_label, algorithm_markers, place_legend, position_labels,
)

HERE = Path(__file__).resolve().parent
FIGURE_SIZE = (10, 8)


def plot_runtimes(summary_path, show_title=False):
	summary = pd.read_csv(summary_path, dtype={"algorithmID": str})
	columns = ["algorithmID", "n_points", "runtime_ms_mean"]
	if summary.empty:
		raise ValueError("The summary contains no data")
	if summary[columns].isna().any().any():
		raise ValueError("The summary contains missing algorithm IDs, point counts, or mean runtimes")
	summary["n_points"] = pd.to_numeric(summary["n_points"], errors="raise")
	summary["runtime_ms_mean"] = pd.to_numeric(summary["runtime_ms_mean"], errors="raise")

	fig, ax = plt.subplots(figsize=FIGURE_SIZE)
	colors = algorithm_colors(summary["algorithmID"])
	markers = algorithm_markers(summary["algorithmID"])
	for algorithm, rows in summary.groupby("algorithmID", sort=False):
		rows = rows.sort_values("n_points")
		ax.plot(rows["n_points"], rows["runtime_ms_mean"] / 1000,
				color=colors[algorithm], marker=markers[algorithm], markersize=9,
				label=algorithm_legend_label(algorithm))
		if algorithm == "5":
			ax.annotate("Multia", (rows["n_points"].iloc[-1], rows["runtime_ms_mean"].iloc[-1] / 1000),
						xytext=(5, 5), textcoords="offset points", fontsize=16)
	ax.set_xlabel("Number of points", fontsize=16)
	ax.set_ylabel("Runtime (s)", fontsize=16)
	if show_title:
		ax.set_title("Mean runtime by number of points", fontsize=16)
	ax.tick_params(axis="both", labelsize=16)
	ax.ticklabel_format(axis="both", style="plain", useOffset=False)
	ax.grid(True, which="both", linestyle="--", alpha=0.4)
	place_legend(ax, ax.lines, "upper left", prop={"size": 16})
	position_labels(fig, ax, ax.texts)
	return fig


def set_log_scale(fig):
	ax = fig.axes[0]
	if ax.get_yscale() == "log":
		return
	if any((line.get_ydata() <= 0).any() for line in ax.lines):
		raise ValueError("A logarithmic Y axis requires positive mean runtimes")
	for line in ax.lines:
		line.set_ydata(line.get_ydata() * 1000)
	for label in ax.texts:
		if isinstance(label, Annotation):
			label.xy = (label.xy[0], label.xy[1] * 1000)
	ax.set_yscale("log")
	ax.relim()
	ax.autoscale_view()
	ax.set_ylabel("Runtime (ms)", fontsize=16)
	ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{Decimal(f'{value:.12g}'):f}"))
	if ax.get_title():
		ax.set_title("Mean runtime by number of points (logarithmic Y axis)", fontsize=16)
	fig.set_size_inches(FIGURE_SIZE)
	place_legend(ax, ax.lines, "upper left", prop={"size": 16})
	position_labels(fig, ax, ax.texts)


def save_plots(summary_path, output_path, show_title=False):
	fig = plot_runtimes(summary_path, show_title)
	try:
		output_path.parent.mkdir(parents=True, exist_ok=True)
		fig.savefig(output_path, dpi=300)
		print(f"Saved runtime graph to {output_path}")
		set_log_scale(fig)
		log_output = output_path.with_name(f"{output_path.stem}_log{output_path.suffix}")
		fig.savefig(log_output, dpi=300)
		print(f"Saved logarithmic runtime graph to {log_output}")
	finally:
		plt.close(fig)


def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--show-title", action="store_true", help="show figure titles")
	args = parser.parse_args()

	tables = HERE / "results" / "tables"
	summary = tables / "summary-stats-range.csv"
	if not summary.is_file():
		summary = tables / "summary-stats.csv"
		if not summary.is_file() or pd.read_csv(summary, usecols=["n_points"])["n_points"].nunique() < 2:
			raise FileNotFoundError("No saved N-range summary. Run an experiment with --n MIN MAX first.")
		print(f"No saved range summary; using previous multi-size summary {summary}")
	save_plots(summary, HERE / "results" / "figures" / "runtimes.png", args.show_title)


if __name__ == "__main__":
	main()
