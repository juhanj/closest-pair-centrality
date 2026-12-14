#!/usr/bin/env python3
"""Plot distance rank versus centrality from summaries generated with --with-ranks.

    python plot_rank_figures.py
    python plot_rank_figures.py --n-points 1000
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from plot_pairness_vs_centrality import (
	figure_dataset_name,
	plot_pairness_vs_centrality,
	write_plot_values_csv,
)

HERE = Path(__file__).resolve().parent
RANK_COLUMN = "pairness_distance_rank_pct"


def save_rank_plot(summary_path, output_path, tables_dir, n_points=None, show_title=False):
	fig = plot_pairness_vs_centrality(
		summary_path, n_points, x_column=RANK_COLUMN, show_title=show_title,
		x_label="Pairness distance rank (%)", title="Pairness Rank vs Centrality",
	)
	try:
		output_path.parent.mkdir(parents=True, exist_ok=True)
		fig.savefig(output_path, dpi=300)
		write_plot_values_csv(
			fig.plot_values, tables_dir / f"{output_path.stem}_values_figure.csv",
			RANK_COLUMN, "x_pairness_distance_rank_pct",
		)
	finally:
		plt.close(fig)


def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--n-points", type=int, help="select the dataset point count")
	parser.add_argument("--show-title", action="store_true", help="show figure titles")
	args = parser.parse_args()
	tables = HERE / "results" / "tables"
	name, repeated = figure_dataset_name(tables / "summary_runs.csv", args.n_points)
	suffix = f"_{name}{'_r' if repeated else ''}"
	save_rank_plot(
		tables / "summary-stats.csv",
		HERE / "results" / "figures" / f"pairness_rank_vs_centrality{suffix}.png",
		tables, args.n_points, args.show_title,
	)


if __name__ == "__main__":
	main()
