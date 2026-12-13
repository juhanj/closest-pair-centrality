function pair = alg_5_proposed ( points )
	% ALG_5_PROPOSED
	%
	% Finds the two most centroid-like points using an information-based
	% scoring of pairwise Euclidean distances.
	%
	% Args:
	%	points (numeric matrix, n-by-d): Coordinates of given points (n >= 2).
	%
	% Returns:
	%	pair (numeric vector, 1-by-2): Row indices into points of the two
	%		highest-scoring nodes, ordered as i < j.
	%
	% Performance:
	%	Time complexity: O(n^2 d)
	%	Memory usage: O(n^2)
	%
	% Notes:
	%	1. Computes pairwise Euclidean distances and rescales them to [0, 1].
	%	2. Converts distances to information I(i,j) = -log(d), floored at
	%	   1e-15 to avoid log(0), with self-information (diagonal) set to 0.
	%	3. Node score is the row sum of I(i,:). High scores indicate many
	%	   close neighbours (centroid-like); the lowest score is the outlier.
	%	4. Equivalent to Mainprog.m (ALGORITHM '5', METHOD 1).

	arguments
		points (:, :) double {mustBeReal, mustBeFinite, mustBeNonempty}
	end

	n_points = size(points, 1);
	if n_points < 2
		error('At least two points are required.');
	end

	% max() : floor to avoid log(0)
	% rescale() : normalise to [0,1]
	% pdist2() : compute pairwise distances
	% All in one step to avoid wasting memory
	normalised_distances = ...
		max(...
			rescale( ...
				pdist2(points, points) ), ...
			1e-15);

	% Convert to information
	% information_matrix = -log( normalised_distances );

	% --- Step 2: Handle Underflow/Precision Loss Near 1 ---
	% For values very close to 1, standard log loses precision.
	% We calculate the delta from 1 and use log1p for maximum accuracy.
	Delta = normalised_distances - 1;
	% --- Step 3: Vectorized Information Calculation ---
	% log1p(x) calculates log(1 + x). Since Delta = L - 1, 
	% log1p(L - 1) is mathematically identical to log(L), but precision-safe.
	information_matrix = -log1p(Delta);

	% Force the diagonal (self-distance) to 0 so a node doesn't measure itself
	information_matrix( 1:n_points+1:end ) = 0;

	information_scores = sum( information_matrix, 2 );

	% O(n)
	[~, selected_pair] = maxk(information_scores, 2);
	pair = selected_pair.';
end
