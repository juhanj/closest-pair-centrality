function pair = alg_1a_centrality_filter_closest_pair( ...
		points, k_central_points, centr_measure )
	% CENTRALITY_FILTER_CLOSEST_PAIR
	%
	% 1. Compute a centrality score C(x_i) for every point (see measures below).
	% 2. Select top k most central points from C.
	% 3. Return the closest pair in k points.
	%
	% Args:
	%	points (numeric matrix, n-by-d)
	%		Point coordinates, one point per row.
	%	k_central_points (integer): 
	% 		Number of most central points to keep (clipped to n)
	%	centr_measure (string, optional): 
	% 		Centrality measure to use. Default is medoid, and also only one tested.
	%   	Options: 'medoid' | 'mean' | 'tukey' | 'graph'
	%
	% Returns
	%	pairs (numeric matrix): 
	% 		A 1-by-2 row of indices into points, ordered by i < j.
	%
	% Performance:
	% 	Time complexity: O(nd) for 'mean', O(n^2 d) for 'medoid', O(n d log n) for 'tukey', O(n log n) for 'graph'.
	%		The pair search adds O(k^2 d)
	% 	Memory complexity: O(n^2) for 'medoid', O(n) for the others.
	%
	% Notes:
	%	- 'mean' costs O(nd) (not O(n^2 d)); memory is O(n^2) for 'medoid'.
	%	- The pair search is brute force, fine for small k.
	%	- k is a fixed parameter (10 in the experiments).

	arguments
		points (:, :) double {mustBeNonempty}
		k_central_points (1, 1) double {mustBeInteger, mustBePositive}
		centr_measure (1, 1) string = "medoid"
	end

	n_points = size(points, 1);
	% Clip k to the number of points, otherwise mink() will error.
	k_central_points = min(k_central_points, n_points);

	% Safety/sanity checks
	assert(n_points >= 2, 'points must contain at least two rows.');
	assert(k_central_points >= 2, 'k must be at least 2.');
	assert(ismember(lower(centr_measure), ["medoid", "mean", "tukey", "graph"]), ...
		'Unknown centr_measure ''%s''.', centr_measure);

	% Calculate centrality scores for all points
	switch lower(centr_measure)
		% Mean distance from x_i to all points (medoid-based).
		case 'medoid' % default
			centrality_scores = mean(pairwise_distances(points), 2);
		% Closeness to the mean of all points: ||x_i - mean(X)||.
		case 'mean'
			centrality_scores = vecnorm(points - mean(points, 1), 2, 2);
		case 'tukey'
			centrality_scores = -tukey_depth(points);
		case 'graph'
			centrality_scores = -knn_indegree(points, 5);
	end

	% Select the k most central points (get indices) ...
	[~, idx] = mink(centrality_scores, k_central_points);
	% ... and find the closest pair among them.
	[first_point_index, second_point_index] = closest_pair_in_subset(points, idx);

	% Return the pair of indices into the original points matrix, ordered by i < j
	pair = [first_point_index(:), second_point_index(:)];
end





function depth = tukey_depth(X)
	% Approximate Tukey depth by minimising over a fixed set of directions.
	% 
	% Approximate Tukey (halfspace) depth: the smallest fraction
	% of points on one side of a hyperplane through x_i, minimised
	% over 360 fixed random directions (close to exact in 2-D);
	% larger = more central. Uses a private seeded RandStream, so
	% it is deterministic and leaves the global RNG untouched.

	% NOT TESTED

	[n, d] = size(X);
	nDir = 360;
	s = RandStream('mt19937ar', 'Seed', 0);
	U = randn(s, d, nDir);
	U = U ./ vecnorm(U, 2, 1);                % unit directions, d-by-nDir
	P = X * U;                                % projections, n-by-nDir
	depth = inf(n, 1);
	for j = 1:nDir
		[~, order] = sort(P(:, j));
		r = zeros(n, 1);
		r(order) = 1:n;                       % r-1 points below, n-r above
		depth = min(depth, min(r, n - r + 1) / n);
	end
end

function indeg = knn_indegree(X, kk)
	% How many other points list each point among their kk nearest neighbours.
	% kNN-graph centrality (in-degree in the 5-NN graph); larger = more central.
	% Needs the Statistics Toolbox (knnsearch).

	% NOT TESTED

	n = size(X, 1);
	kk = min(kk, n - 1);
	idx = knnsearch(X, X, 'K', kk + 1);
	indeg = accumarray(reshape(idx(:, 2:end), [], 1), 1, [n 1]);
end
