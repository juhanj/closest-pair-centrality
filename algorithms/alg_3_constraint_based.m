function pair = alg_3_constraint_based( ...
		points, centrality_constraint_tau, constraint_method )
	% CONSTRAINT_BASED
	%
	% Finds the closest pair of points subject to a centrality constraint.
	%
	% Centrality is measured as Euclidean distance from the dataset centroid
	% (arithmetic mean). Smaller values indicate more central points.
	%
	% Constraint methods:
	%
	%	"individual_radius"
	%		Both points must be within tau/2 of the centroid.
	%
	%	"paper_pair_sum"
	%		The sum of the two centrality distances must be at least tau.
	%		This reproduces the original paper's formulation.
	%
	% Args:
	%	points (n-by-d point matrix)
	%	centrality_constraint_tau (1, 1) double
	%		Nonnegative threshold used by the selected constraint.
	%	constraint_method (1, 1) string
	%		"individual_radius" or "paper_pair_sum"
	%
	% Returns:
	% 	pair (1-by-2 integer vector)
	%		Indices of the selected point pair, ordered so that pair(1) < pair(2).
	%		Returns a 0-by-2 array if no feasible pair exists.
	%
	% Performance:
	%   Time complexity:
	%       O(n²d)
	%
	%   Memory usage:
	%       O(n²)
	%
	%	Note: The paper's >= pair-sum rule applied to distance-to-mean scores
	%	selects pairs with a large total distance from the mean. It is implemented
	%	literally for comparison, although this is opposite to "more central".

	arguments
		points (:, :) double {mustBeNonempty, mustBeReal, mustBeFinite}
		centrality_constraint_tau (1, 1) double {mustBeNonnegative, mustBeFinite}
		constraint_method (1, 1) string {mustBeMember(constraint_method, ...
			["individual_radius", "paper_pair_sum"])} = "individual_radius"
	end

	assert(size(points, 1) >= 2, 'points must contain at least two rows.');

	% Centrality measure: distance to dataset centroid (mean).
	centrality_distances = vecnorm(points - mean(points, 1), 2, 2);

	switch constraint_method
		case "individual_radius"
			pair = closest_pair_within_radius( ...
				points, centrality_distances, centrality_constraint_tau);
		case "paper_pair_sum"
			pair = closest_pair_above_centrality_sum( ...
				points, centrality_distances, centrality_constraint_tau);
	end
end



function pair = closest_pair_within_radius( points, centrality_distances, threshold_tau)
	% CLOSEST_PAIR_WITHIN_RADIUS
	%
	% Selects the closest pair of points that are both within threshold_tau/2
	% of the mean (centroid) of the dataset.
	% Same as Mikko's version, but different from the paper algorithm.
	eligible_point_indices = find(centrality_distances <= threshold_tau / 2);

	if numel(eligible_point_indices) < 2
		pair = zeros(0, 2);
		return;
	end

	[first_point_index, second_point_index] = ...
		closest_pair_in_subset(points, eligible_point_indices);
	pair = [first_point_index(:), second_point_index(:)];
end



% function pair = closest_pair_above_centrality_sum(points, centrality_distances, threshold_tau)
% 	n_points = size(points, 1);
% 	feasible_pairs = triu( ...
% 		centrality_distances + centrality_distances.' >= threshold_tau, 1);

% 	pair = zeros(0, 2);
% 	if ~any(feasible_pairs(:))
% 		return;
% 	end

% 	distance_matrix = pairwise_distances(points);
% 	distance_matrix(~feasible_pairs) = inf;
% 	[~, linear_index] = min(distance_matrix(:));
% 	[first_point_index, second_point_index] = ...
% 		ind2sub([n_points, n_points], linear_index);
% 	pair = [first_point_index, second_point_index];
% end
