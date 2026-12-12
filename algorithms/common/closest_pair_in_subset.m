function [first_point_index, second_point_index] = ...
	closest_pair_in_subset(points, subsetIndices)
	% CLOSEST PAIR IN SUBSET
	% 
	%   Returns the row indices of the closest pair among the points listed 
	% 	in subsetIndices. Closest meaning the pair with the smallest 
	% 	Euclidean distance from each other.
	% 
	%	Time complexity is O(n^2 d), where n=subset points and d=dimensions.
	%   Memory usage is O(1)

	%	Args:
	%		points (numeric matrix, n-by-d): Coordinates of all points.
	%		subsetIndices (integer vector): Row indices of the eligible 
	% 			points to search. Must have at least two elements.
	% 
	%   Returns
	%		[first point index, second point index] (integer scalars or []): 
	% 			Row indices of the closest pair.

	arguments
		points (:, :) double {mustBeNonempty}
		subsetIndices (:, 1) double {mustBeInteger, mustBePositive}
	end

	subsetIndices = subsetIndices(:);
	subset_points = numel(subsetIndices); % numel = number of elements

	assert(subset_points >= 2, 'points must contain at least two rows.');

	% O(1) memory efficient version 
	best_distance_squared = inf;
	first_point_index = [];
	second_point_index = [];

	for row = 1:subset_points-1

		point_i = points(subsetIndices(row), :);

		for j = row+1:subset_points

			difference = ...
				point_i - points(subsetIndices(j), :);

			distance_squared = sum(difference.^2);

			if distance_squared < best_distance_squared
				best_distance_squared = distance_squared;
				first_point_index = subsetIndices(row);
				second_point_index = subsetIndices(j);
			end

		end
	end



	% Slightly faster matlb optimized version, but O(m d) memory
	% for i = 1:n_points-1
	% 	remaining_points = ...
	% 		points(subsetIndices(i+1:end), :);
	% 	differences = ...
	% 		remaining_points - points(subsetIndices(i), :);
	% 	distances_squared = sum(differences.^2, 2);
	% 	[local_best, local_index] = min(distances_squared);
	% 	if local_best < best_distance_squared
	% 		best_distance_squared = local_best;
	% 		first_point_index = subsetIndices(i);
	% 		second_point_index = ...
	% 			subsetIndices(i + local_index);
	% 	end
	% end



	% MEMORY-HEAVY BRUTE FORCE (O(n^2 d) time, O(n^2) memory)
	% Compute the pairwise distance matrix for the subset of points.
	% distanceMatrix = pairwise_distances(points(subsetIndices, :));
	% distanceMatrix(1:numel(subsetIndices)+1:end) = inf; % ignore self-distances
	
	% [~, linearIndex] = min( distanceMatrix(:) );
	% [rowIndex, colIndex] = ind2sub( size(distanceMatrix), linearIndex );

	% first_point_index = subsetIndices(rowIndex);
	% second_point_index = subsetIndices(colIndex);

	% if first_point_index > second_point_index
	%     [first_point_index, second_point_index] = deal(second_point_index, first_point_index);
	% end
end