function pair = alg_5_proposed ( points )
	%PROPOSED Algorithm 5: proposed information-based centroid and close pair.
	%   pairs = alg_5_proposed(points)
	%
	%   1. Compute all pairwise Euclidean distances and rescale them to [0,1].
	%   2. Convert to "information" I(i,j) = -log(distance) (distances floored at
	%      1e-15 to avoid log(0); self-information set to 0).
	%   3. Node score = sum of I(i,:). Close points contribute a lot, so a high
	%      score means the point has many close neighbours (centroid-like).
	%   4. The pair is the two nodes with the highest scores (the red and orange
	%      points in Mainprog.m's plot); the lowest-score node is the outlier.
	%
	%   Args:
	%		points  n-by-d point matrix (n >= 2)
	%
	%   Returns:
	%		pair	1-by-2 row indices into points of the two highest-scoring nodes,
	%				ordered as i < j
	%
	%   Complexity: O(n^2 d).
	%   Mainprog.m (ALGORITHM '5', METHOD 1) is a script with a hardcoded dataset;
	%   this is the same computation as a function. METHOD 1 there encodes pairs
	%   of coordinates as complex numbers purely as a speed trick for computing the
	%   Euclidean distance matrix; pairwise_distances gives the same matrix.

	arguments
		points (:, :) double {mustBeReal, mustBeFinite, mustBeNonempty}
	end

	n_points = size(points, 1);
	if n_points < 2
		error('At least two points are required.');
	end
	minimum_distance = 1e-15;

	distance_matrix = pairwise_distances(points);

	normalised_distances = rescale(distance_matrix); % rescale to [0,1]
	normalised_distances = max(normalised_distances, minimum_distance); % avoid log(0)

	information_matrix = -log(normalised_distances);

	% Force the diagonal (self-distance) to 0 so a node doesn't measure info to itself
	information_matrix(1:n_points+1:end) = 0;

	information_scores = sum(information_matrix, 2);

	[~, score_ranking] = sort(information_scores, 'descend');
	selected_pair = sort(score_ranking(1:2));
	pair = selected_pair(:).';
end
