function paretoPairs = alg_4_pareto_front_pairs(points)
	% PARETO_FRONT_PAIRS
	%	
	% Returns all non-dominated pairs by distance and combined centrality.
	%	
	% Args:
	%	points  n-by-d point matrix (n >= 2)
	% Returns:
	%	paretoPairs  m-by-4 matrix: [index1, index2, distance, centrality]
	%	  Centrality is the sum of the points' mean distances to all points.
	%	  Smaller distance and centrality values are better.
	% 
	% Perfomance
	% 	Time complexity:
	% 	Memory usage:
	% 
	% Notes:

	arguments
		points (:, :) double {mustBeNonempty, mustBeReal, mustBeFinite}
	end

	assert(size(points,1) >= 2, 'points must contain at least two rows.');

	% paretoPairs = mikkosOriginalVersion(points);
	paretoPairs = myVersion(points);
end

function paretoPairs = myVersion( points )
	n_points = size(points, 1);

	pair_distance_matrix = pairwise_distances(points);

	% Distance to the centroid (coordinate-wise mean).
	% coordinate_mean = mean(points, 1);
	% centrality = vecnorm(points - coordinate_mean, 2, 2);

	% Distance to the coordinate-wise median.
	coordinate_median = median(points, 1);
	centrality = vecnorm(points - coordinate_median, 2, 2);

	% Median distance to all points.
	% centrality = median(pair_distance_matrix, 2);

	% Mean distance to all points, or medoid-style score.
	% centrality = mean(pair_distance_matrix, 2); % computed from the distance matrix.

	% Mean distance to all points, computed point by point.
	% centrality = zeros(n_points, 1);
	% for point_index = 1:n_points
	% 	centrality(point_index) = ...
	% 		mean(vecnorm(points - points(point_index,:), 2, 2));
	% end

	[I, J] = find(triu(true(n_points), 1));
	candidate_pair_distances = pair_distance_matrix(sub2ind([n_points n_points], I, J));
	candidate_pair_centrality_sums = centrality(I) + centrality(J);

	[~, order] = sortrows([candidate_pair_distances candidate_pair_centrality_sums]); % by d, then c
	candidate_pair_distances = candidate_pair_distances(order); 
	candidate_pair_centrality_sums = candidate_pair_centrality_sums(order); 
	I = I(order); 
	J = J(order);

	% Sweep in increasing d: a pair is non-dominated iff its c is below every
	% earlier c, or it exactly ties the pair that set the current best.
	keep = false(size(candidate_pair_distances));
	best_centrality = inf; 
	best_distance = nan;
	for point_index = 1:numel(candidate_pair_distances)
		if candidate_pair_centrality_sums(point_index) < best_centrality
			keep(point_index) = true;
			best_centrality = candidate_pair_centrality_sums(point_index); 
			best_distance = candidate_pair_distances(point_index);
		elseif candidate_pair_centrality_sums(point_index) == best_centrality && candidate_pair_distances(point_index) == best_distance
			keep(point_index) = true;
		end
	end

	paretoPairs = [I(keep) J(keep) candidate_pair_distances(keep) candidate_pair_centrality_sums(keep)];
end

function pair = mikkosOriginalVersion( X )
	n = size(X,1);

	% Centrality: average distance
	C = zeros(n,1);
	for i = 1:n
		C(i) = mean(vecnorm(X - X(i,:), 2, 2));
	end

	pairs = [];
	for i = 1:n
		for j = i+1:n
			d = norm(X(i,:) - X(j,:));
			c = C(i) + C(j);
			pairs = [pairs; i, j, d, c];
		end
	end

	% Pareto filtering
	pareto = [];
	for a = 1:size(pairs,1)
		dominated = false;
		for b = 1:size(pairs,1)
			if b ~= a
				%if pairs(b,3) <= pairs(a,3) && pairs(b,4) >= pairs(a,4) ...
				if pairs(b,3) <= pairs(a,3) && pairs(b,4) <= pairs(a,4) ...
				&& (pairs(b,3) < pairs(a,3) || pairs(b,4) < pairs(a,4)) 
				%&& (pairs(b,3) < pairs(a,3) || pairs(b,4) > pairs(a,4))
					dominated = true;
					break;
				end
			end
		end
		if ~dominated
			pareto = [pareto; pairs(a,:)];
		end
	end

	pair = pareto;
end