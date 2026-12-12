function pair = alg_1b_geometric_median_pair( points, k_central_points )
% GEOMETRIC_MEDIAN_PAIR
%	
%	Estimates the geometric median, selects the points nearest to it,
%	then finds the closest pair among those points.
%
%	Args:
%		points (numeric matrix, n-by-d): Point coordinates, one point per row.
%		k_central_points (integer): Number of points to select for 
%			closest pair search space
%
%	Returns:
%		pair (numeric matrix): A 1-by-2 row of indices into points, ordered
%			i < j, or empty if none are found.
%
%	Complexity: O(100 n) for the median, O(k^2) for the pair search.
%	Original: git-repo-code/geometric_median_pair.m (plotting/timing removed;
%	ties in the closest pair now go to the first pair, not the last).
%
%	Notes:
%     The median is estimated using 100 fixed Weiszfeld iterations,
%     starting at the mean. It is not necessarily the exact median.
%     The pair search costs O(k^2 d), where k is the number selected.

arguments
	points (:, :) double {mustBeNonempty}
	k_central_points (1, 1) double {mustBeInteger, mustBePositive}
end

n_points = size(points, 1);

assert(n_points >= 2, 'points must contain at least two rows.');
assert(k_central_points >= 2, 'k must be at least 2.');

% Clip k to the number of points, otherwise mink() will error.
k_central_points = min(k_central_points, n_points);

geom_median_estimate = geometric_median(points);

distances_to_geom_median = vecnorm(points - geom_median_estimate, 2, 2);

[~, central_point_indices] = mink(distances_to_geom_median, k_central_points);

[first_index, second_index] = closest_pair_in_subset(points, central_point_indices);

pair = [first_index(:), second_index(:)];
end

function median_estimate = geometric_median( points )
	% Weiszfeld's algorithm. Distances are floored at 1e-12 so a point that
	% coincides with the current estimate does not cause division by zero.
	median_estimate = mean(points, 1);
	for iter = 1:100
		distances_to_median = vecnorm(points - median_estimate, 2, 2);
		weights = 1 ./ max(distances_to_median, 1e-12);
		median_estimate = sum(points .* weights, 1) / sum(weights);
	end
end
