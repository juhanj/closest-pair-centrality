function pair = alg_2_weighted_scalarization(points, distance_weight_lambda)
	% WEIGHTED_SCALARIZATION
	%	
	%	Finds the point pair that minimises a weighted combination of:
	%		- Pairwise distance (smaller is better)
	%		- Centrality of the two points (more central is better)
	%	
	%	Perfomance:
	%		- Time complexity is O(n^2 d), where n=points and d=dimensions.
	% 		- Memory usage is O(n d) OR faster full matrix is O(n^2)
	% 
	%	Args:
	%		points (n-by-d point matrix)
	%		distance_weight_lambda (double, 0...1):
	%			Weight assigned to pairwise distance.
	% 			1 = only distance, 0 = only centrality.
	%	
	%	Returns:
	%		pair  1-by-2 row indices into points, ordered as i < j
	%	
	%	Notes:
	%		- Centrality is computed as the mean distance to all other points,
	%			matching the original paper's medoid-style formulation.
	%		- Distance and centrality are not normalised. Consequently, 
	% 			the effect of lambda depends on the scale of the dataset.
	%		- Weighted-sum optimisation can only find solutions on the convex
	%			part of the Pareto front.

	arguments
		points (:, :) double {mustBeNonempty, mustBeReal, mustBeFinite}
		distance_weight_lambda (1, 1) double {mustBeNonnegative, mustBeInRange(distance_weight_lambda, 0, 1)}
	end
	
	n_points = size(points, 1);

	assert(n_points >= 2, 'points must contain at least two rows.');

	pair = memory_efficient_loop_search(points, distance_weight_lambda, n_points);
	% pair = vectories_matrix(points);

	% return pair
end





function pair = memory_efficient_loop_search ( points, distance_weight_lambda, n_points )
	% MEMORY_EFFICIENT_LOOP_SEARCH
	%
	% Evaluates every possible point pair and returns the pair with the
	% smallest weighted objective value.
	%
	% This implementation avoids constructing large n-by-n matrices and is
	% intended for large datasets where memory consumption is important.
	%
	% Performance:
	%   Time complexity:
	%       O(n²d)
	%
	%   Memory usage:
	%       O(nd)
	%
	% Args:
	%   points (n-by-d double)
	%       Input point coordinates.
	%
	%   distance_weight_lambda (double)
	%       Weight assigned to pairwise distance.
	%
	%   n_points (integer)
	%       Number of points in the dataset.
	%
	% Returns:
	%   pair (1-by-2 integer vector)
	%       Row indices of the best point pair.
	
	% Mean distance to all points, computed point by point; smaller means more central.
	centrality = zeros(n_points, 1);
	for point_index = 1:n_points
		centrality(point_index) = mean(vecnorm(points - points(point_index,:), 2, 2));
	end

	best_objective = inf;
	best_pair = zeros(1,2);

	for first_point_index = 1:n_points-1
		for second_point_index = first_point_index+1:n_points

			pair_distance = ...
				norm(points(first_point_index,:) ...
				- points(second_point_index,:));

			objective = ...
				distance_weight_lambda * pair_distance ...
				+ (1 - distance_weight_lambda) * ...
				(centrality(first_point_index) ...
				+ centrality(second_point_index));

			if objective < best_objective
				best_objective = objective;
				best_pair = [first_point_index second_point_index];
			end
		end
	end

	pair = best_pair;
end





function pair = faster_full_matrix ( points, distance_weight_lambda, n_points )
	distance_matrix = pairwise_distances(points);
	distances_to_mean = vecnorm(points - mean(points, 1), 2, 2);
	objective_matrix = ...
		distance_weight_lambda * distance_matrix ...
		+ (1 - distance_weight_lambda) * (distances_to_mean + distances_to_mean.');

	% Upper triangular part of the comparison matrix
	objective_matrix(tril(true(n_points))) = inf; % only pairs i<j
	[~, linear_index] = min(objective_matrix(:));

	[first_point_index, second_point_index] = ind2sub([n_points n_points], linear_index);
	pair = [first_point_index, second_point_index];
end