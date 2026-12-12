function distanceMatrix = pairwise_distances( points )
	% PAIRWISE_DISTANCES
	%
	%   Returns an euclidean distances matrix between 
	%   all pairs of points in the input matrix.
	%
	%	Time complexity is O(n^2 d), where n=points and d=dimensions.
	%   Memory usage is O(n^2)
	% 
	%   Args:
	%		points (numeric matrix, n-by-d): Coordinates of given points.
	%
	%   Returns:
	%		distanceMatrix (numeric matrix, n-by-n): Pairwise Euclidean distances.

	arguments
		points (:, :) double {mustBeNonempty, mustBeReal, mustBeFinite}
	end

	n_points = size( points, 1 );
	n_dimensions = size( points, 2 );

	squared_distances = zeros( n_points, n_points );
	
	for dimension = 1:n_dimensions

		coordinate_differences = ...
			points(:, dimension) - points(:, dimension).';
		
		squared_distances = ...
			squared_distances + (coordinate_differences.^2);
			
	end

	distanceMatrix = sqrt(squared_distances);
end
