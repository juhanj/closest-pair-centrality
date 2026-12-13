function pair = alg_1c_graph_based_pair(points, k_central_nodes, knn_k, adjacent)
	% GRAPH_BASED_PAIR
	% 
	% Finds a point pair using a graph-based definition of centrality.
	%
	% Algorithm:
	%   1. Build a k-nearest-neighbour (kNN) graph.
	%   2. Measure graph centrality as kNN in-degree, i.e. the number of
	%      other points that include a point among their knn_k nearest
	%      neighbours.
	%   3. Select the k_central_nodes most central points.
	%   4. Find the closest pair among the selected central points.
	%
	%   If adjacent is true, only pairs connected by a kNN edge are
	%   considered. Two points are adjacent if either point appears in the
	%   other's neighbour list.
	%
	% Args:
	%   points (n-by-d double)
	%       Input point coordinates. Must have at least two rows.
	%
	%   k_central_nodes (positive integer)
	%       Number of central points to retain for the final pair search.
	%       Values greater than n are clipped to n.
	%
	%   knn_k (positive integer)
	%       Number of nearest neighbours used when constructing the kNN
	%       graph. Values greater than n-1 are clipped to n-1.
	%
	%   adjacent (logical, default true)
	%       Controls the final pair search:
	%
	%       true
	%           Search only among graph-adjacent pairs.
	%
	%       false
	%           Search all pairs among the selected central points.
	%
	% Returns:
	%   pair (1-by-2 integer vector)
	%       Indices of the selected point pair, ordered so that 1st < 2nd.
	%
	%       Returns a 0-by-2 array if no valid pair exists.
	%
	% Performance:
	%   Time complexity:
	% 		O(kNN search) + O(k²d)
	% 		Worst case: O(n²d)
	%   Memory usage:
	%       O(nd + n·knn_k + k²)
	% 		Worst case: O(n²)
	%
	% Notes:
	%   - Centrality is based on graph structure rather than geometric
	%     distance from the data centroid.
	%
	%   - Larger in-degree indicates a point located in a denser and more
	%     frequently referenced region of the dataset.
	%
	%   - MATLAB's knnsearch may use a kd-tree for low-dimensional data,
	%     but performance becomes closer to brute-force search as the number
	%     of dimensions increases.
	%
	% CHANGED vs git-repo-code/graph_based_pair.m:
	% 	- The original centrality, out-degree sum(idx > 0), equals knn_k for every
	% 		node, so its "top k" were simply the first k rows. In-degree is used.
	% 	- The original ignored adjacency (adjacent=false reproduces that) and
	% 		returned coordinates; this returns indices.

	arguments
		points (:, :) double {mustBeNonempty, mustBeReal, mustBeFinite}
		k_central_nodes (1, 1) double {mustBeInteger, mustBePositive}
		knn_k (1, 1) double {mustBeInteger, mustBePositive}
		adjacent (1, 1) logical = true
	end
	assert(size(points,1) >= 2, 'points must contain at least two rows.');

	pair = mikkosOriginalVersion(points, k_central_nodes, knn_k);
	% pair = myVersion(points);
end




function pair = myVersion( points, k_central_nodes, knn_k, adjacent )
	n_points = size(points, 1);
	% Clip impossible requests rather than erroring.
	k_central_nodes = min(k_central_nodes, n_points);
	knn_k = min(knn_k, n_points - 1);

	neighbor_indices = knnsearch(points, points, 'K', knn_k + 1);
	neighbor_indices = neighbor_indices(:, 2:end); % drop self-match

	in_degree = accumarray(neighbor_indices(:), 1, [n_points 1]);
	[~, centrality_order] = sort(in_degree, 'descend');
	central_indices = centrality_order(1:k_central_nodes);

	if ~adjacent
		[p, q] = closest_pair_in_subset(points, central_indices);
		pair = [p, q];
		return;
	end

	adjacency_matrix = sparse(repmat((1:n_points)', knn_k, 1), neighbor_indices(:), true, n_points, n_points);
	adjacency_matrix = adjacency_matrix | adjacency_matrix.'; % undirected adjacency
	distance_matrix = pdist2(points(central_indices, :), points(central_indices, :));

	is_adjacent = full( ...
		adjacency_matrix(central_indices, central_indices));
	distance_matrix(~is_adjacent) = inf;

	[minimum_distance, lin] = min(distance_matrix(:));
	if isinf(minimum_distance)
		pair = zeros(0, 2);
		return;
	end
	[a, b] = ind2sub(size(distance_matrix), lin);
	pair = sort([central_indices(a), central_indices(b)]);
end

function pair = mikkosOriginalVersion( X, k, knn_k )
	n = size(X,1);

	% Build kNN graph
	%[idx, ~] = knnsearch(X, X, 'K', knn_k+1);
	[idx, D] = knnsearch(X, X, 'K', knn_k+1);
	idx = idx(:,2:end); % remove self
	D = D(:,2:end); % remove self

	% Graph centrality: degree (local density)
	%degree = sum(idx > 0, 2)
	degree = sum(D(idx(:,:)),2);

	% Select top k central nodes
	%[~, topIdx] = maxk(degree, k);
	[~, topIdx] = mink(degree, k);
	S = X(topIdx,:);

	% Find closest adjacent pair
	bestDist = inf;
	pair = zeros(0, 2);

	for i = 1:k
		xi = S(i,:);
		for j = 1:k
			if i ~= j
				d = norm(xi - S(j,:));
				if d < bestDist
					bestDist = d;
					pair = sort([topIdx(i), topIdx(j)]);
				end
			end
		end
	end
end