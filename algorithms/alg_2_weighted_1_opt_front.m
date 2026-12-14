function [pairs, lambdas] = alg_2_weighted_1_opt_front(points, lambdas, max_matrix_points)
	% ALG_2_WEIGHTED_SCALARIZATION
	%
	% Finds point pairs that minimise a weighted combination of pairwise
	% distance and medoid-style centrality across one or more lambda weights.
	%
	% Args:
	%	points (numeric matrix, n-by-d): Coordinates of given points (n >= 2).
	%	lambdas (numeric vector, optional): Weights in [0, 1] for pairwise
	%		distance (1 = only distance, 0 = only centrality).
	%		Defaults to 0 : 0.05 : 1.
	%	max_matrix_points (numeric scalar, optional): Point count threshold
	%		for switching from full-matrix to memory-efficient search.
	%		Defaults to 10 000. Testing shows speed diff is same at this point.
	%
	% Returns:
	%	pairs (numeric matrix, k-by-2): Row indices [i, j] (i < j) of the best
	%		pair for each corresponding lambda (1-by-2 for a single lambda).
	%	lambdas (numeric vector, 1-by-k): The lambda values evaluated.
	%
	% Performance:
	%	Time complexity: O(n^2 (d + k)), where k = length(lambdas)
	%	Memory usage:
	%		- n <= 10,000: O(n^2) (fast full-matrix path)
	%		- n >  10,000: O(nd + k) (row-by-row memory-efficient path)
	%
	% Notes:
	%	- Centrality is the mean distance to all other points (medoid-style).
	%	- Distance and centrality are not normalised; the effect of lambda
	%	  depends on dataset scale.
	%	- Weighted-sum optimisation only finds solutions on the convex part
	%	  of the Pareto front.

	arguments
		points (:, :) double {mustBeNonempty, mustBeReal, mustBeFinite}
		lambdas (1, :) double {mustBeNonempty, mustBeInRange(lambdas, 0, 1)} = 0:0.05:1
		max_matrix_points (1, 1) double {mustBeNonnegative} = 10000
	end

	n_points = size(points, 1);
	assert(n_points >= 2, 'points must contain at least two rows.');

	if n_points <= max_matrix_points
		pairs = fast_matrix_search(points, lambdas);
	else
		pairs = memory_efficient_search(points, lambdas);
	end
end

function pairs = fast_matrix_search(points, lambdas)
	% FAST_MATRIX_SEARCH
	%
	% Evaluates all pairs using a precomputed n-by-n distance matrix.
	% Fastest for n <= 10,000; uses O(n^2) memory.
	n_points = size(points, 1);
	distance_matrix = pdist2(points, points);
	centrality = mean(distance_matrix, 2);
	centrality_sum = centrality + centrality.';
	mask = tril(true(n_points));

	pairs = zeros(numel(lambdas), 2);
	for idx = 1:numel(lambdas)
		w = lambdas(idx);
		objective_matrix = w * distance_matrix + (1 - w) * centrality_sum;
		objective_matrix(mask) = inf;

		[~, linear_index] = min(objective_matrix, [], 'all');
		[i, j] = ind2sub([n_points, n_points], linear_index);
		pairs(idx, :) = [i, j];
	end
end

function pairs = memory_efficient_search(points, lambdas)
	% MEMORY_EFFICIENT_SEARCH
	%
	% Evaluates pairs row by row to avoid allocating an n-by-n distance matrix.
	% Uses O(nd + k) memory; preferred when n > 10,000.
	n_points = size(points, 1);
	n_lambdas = numel(lambdas);

	centrality = zeros(n_points, 1);
	for i = 1:n_points
		centrality(i) = mean(pdist2(points(i, :), points));
	end

	best_obj = inf(n_lambdas, 1);
	pairs = zeros(n_lambdas, 2);

	for i = 1:n_points-1
		d = pdist2(points(i, :), points(i+1:end, :)).';
		c_sum = centrality(i) + centrality(i+1:end);

		for idx = 1:n_lambdas
			w = lambdas(idx);
			[min_val, rel_j] = min(w * d + (1 - w) * c_sum);
			if min_val < best_obj(idx)
				best_obj(idx) = min_val;
				pairs(idx, :) = [i, i + rel_j];
			end
		end
	end
end