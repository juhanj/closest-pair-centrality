function run_algorithm(outRoot, rawResultsDir, stamp, algorithmList, datasetMode, datasetIDs, pointCounts, seeds, customDatasetPath, showTitle)
	% Run algorithms (from ./algorithms) on many datasets in ONE MATLAB session.
	%   outRoot       results root
	%   rawResultsDir where the raw per-algorithm output is written (merged by run_experiment.py)
	%   stamp         date-time string written into the append-only logs
	%   algorithmList cellstr of algorithm ids: '1a','1b','1c','2','3','4','5'
	%   datasetMode   'random' or 'custom'
	%   datasetIDs    cellstr of dataset identifiers
	%   pointCounts   1-by-N vector, point count per dataset
	%   seeds         1-by-N vector, 32-bit seed per dataset (used in random mode)
	%   customDatasetPath path to custom dataset CSV/TXT (used in custom mode)
	% Per algorithm: ONE append-only log <outRoot>/alg_<alg>/log/alg_<alg>.log, and
	% ONE raw file <rawDir>/raw_<alg>.csv with dataset_id,point1_index,point2_index,runtime_s
	% (empty indices = no pair).
	if nargin < 10, showTitle = false; end

	here = fileparts(mfilename('fullpath'));
	addpath(fullfile(here, 'algorithms'));
    addpath(fullfile(here, 'algorithms', 'common'));

	% Suppress headless rendering fallback noise in batch runs.
	warningState = warning('off', 'MATLAB:hg:AutoSoftwareOpenGL');
	warningCleanup = onCleanup(@() warning(warningState)); %#ok<NASGU>

	num_datasets = numel(datasetIDs);
	if numel(pointCounts) ~= num_datasets || numel(seeds) ~= num_datasets
		error('pointCounts and seeds must match datasetIDs length.');
	end
	datasetDir = fullfile(rawResultsDir, 'datasets');
	ensure_directory(datasetDir);
	datasetPaths = cell(num_datasets, 1);

	if strcmp(datasetMode, 'custom')
		customPoints = readmatrix(customDatasetPath);
		if size(customPoints, 1) < 2 || size(customPoints, 2) < 1 || any(~isfinite(customPoints(:)))
			error('Custom dataset must contain at least two finite numeric points.');
		end
	else
		customPoints = [];
	end

	for datasetIndex = 1:num_datasets
		datasetID = string(datasetIDs{datasetIndex});
		if strcmp(datasetMode, 'random')
			points = generate_random_points(pointCounts(datasetIndex), seeds(datasetIndex));
		else
			points = customPoints;
		end

		originalCount = size(points, 1);
		points = unique(points, 'rows', 'stable');
		if size(points, 1) < originalCount
			fprintf(2, 'WARNING: [%s] removed %d duplicate points.\n', datasetID, originalCount - size(points, 1));
		end
		if size(points, 1) < 2
			error('Dataset %s must contain at least two distinct points after removing duplicates.', datasetID);
		end

		datasetPath = fullfile(datasetDir, sprintf('%s.csv', datasetID));
		writematrix(points, datasetPath);
		datasetPaths{datasetIndex} = datasetPath;
		fprintf('Dataset: %s | N=%d | D=%d\n', datasetID, size(points, 1), size(points, 2));
	end

	% Warm-up so first-call overhead does not end up in the first timing
	warmupPoints = rand(50, 2);
	for algorithmIndex = 1:numel(algorithmList)
		algorithmID = algorithmList{algorithmIndex};
		try
			call_algorithm(algorithmID, warmupPoints);
		catch
		end
	end

	ensure_directory(rawResultsDir);
	for algorithmIndex = 1:numel(algorithmList)
		algorithmID = algorithmList{algorithmIndex};
		algorithmPrefix = ['alg_' algorithmID];
		algDir = fullfile(outRoot, algorithmPrefix);
		logDir = fullfile(algDir, 'log');
		ensure_directory(logDir);
		logFile = fullfile(logDir, [algorithmPrefix '.log']);
		logHandle = fopen(logFile, 'a');
		if logHandle < 0
			error('Could not open algorithm log file: %s', logFile);
		end
		fprintf(logHandle, '\n=== Run started: %s ===\n', stamp);
		fclose(logHandle);
		diary(logFile);
		fprintf('=== Algorithm %s ===\n', algorithmID);
		resultRows = cell(num_datasets, 1);

		for datasetIndex = 1:num_datasets
			datasetID = string(datasetIDs{datasetIndex});
			points = readmatrix(datasetPaths{datasetIndex});

			[pairs, runtime] = run_algorithm_on_points(algorithmID, points);

			fprintf('\t%s: runtime=%.2f s | pairs=%d\n', datasetID, runtime, size(pairs, 1));
			if isempty(pairs)
				fprintf('WARNING: [%s] no pair returned\n', datasetID);
				pairs = [NaN NaN];
			end

			pairCount = size(pairs, 1);
			resultRows{datasetIndex} = table(...
				repmat(datasetID, pairCount, 1), pairs(:, 1), pairs(:, 2), repmat(runtime, pairCount, 1), ...
				'VariableNames', {'dataset_id', 'point1_index', 'point2_index', 'runtime_s'}...
			);

			% Remember last iteration's data
			lastPoints = points;
			lastPairs = pairs;
			lastDatasetID = datasetID;

		end
		
		results = vertcat(resultRows{:});

		% Generate a single diagnostic figure using the final dataset only.
		figureDir = fullfile(outRoot, 'figures');
		ensure_directory(figureDir);
		figureFile = fullfile(figureDir, [algorithmPrefix '_result_figure.png']);
		plot_algorithm_result( ...
			lastPoints, ...
			lastPairs, ...
			algorithmID, ...
			lastDatasetID, ...
			figureFile, showTitle);

		diary off;
		writetable(results, ...
			fullfile(rawResultsDir, ['raw_' algorithmID '.csv']));
	end
end


function plot_algorithm_result(points, pairs, alg, dataset_id, outputFile, showTitle)

    if size(points, 2) == 1
        plotPoints = [points zeros(size(points, 1), 1)];
    else
        plotPoints = points(:, 1:2);
    end
    fig = figure('Visible','off');
    cleanup = onCleanup(@() close(fig));

    ax = axes(fig);
    hold(ax,'on');

    blue = [0.2 0.45 0.8];
    green = [0.2 0.8 0.3];
    orange = [0.9290 0.6940 0.1250];

    pointsHandle = scatter(ax, plotPoints(:,1), plotPoints(:,2), 12, blue, 'filled');

    center = median(points, 1);
    if numel(center) == 1, center(2) = 0; end
    centerHandle = scatter(ax, center(1), center(2), 72, 'd', ...
        'MarkerFaceColor', green, ...
        'MarkerEdgeColor', 'k');

	numPoints = size(points, 1);

    valid = all(isfinite(pairs),2) & ...
            all(pairs >= 1,2) & ...
            all(pairs <= numPoints,2);

    pairs = pairs(valid,:);

	legendHandles = [pointsHandle centerHandle];
	legendLabels = {'Data points','Centrality center'};

    if ~isempty(pairs)
        pairX = [plotPoints(pairs(:,1),1), plotPoints(pairs(:,2),1), nan(size(pairs,1),1)]';
        pairY = [plotPoints(pairs(:,1),2), plotPoints(pairs(:,2),2), nan(size(pairs,1),1)]';
        plot(ax, pairX(:), pairY(:), '--', 'Color', [0.35 0.35 0.35], ...
            'LineWidth', 0.5, 'HandleVisibility', 'off');

        firstHandle = scatter(ax, plotPoints(pairs(:,1),1), plotPoints(pairs(:,1),2), ...
            36, 'r', 'filled');

        secondHandle = scatter(ax, plotPoints(pairs(:,2),1), plotPoints(pairs(:,2),2), ...
            36, orange, 'filled');

		legendHandles = [legendHandles firstHandle secondHandle];
		legendLabels = [legendLabels {'First point (point1_index)','Second point (point2_index)'}];
    end

	legend(ax, legendHandles, legendLabels, 'Interpreter', 'none');

    if showTitle
        titleText = sprintf('Algorithm %s - %s', alg, dataset_id);
        if size(points, 2) > 2
            titleText = sprintf('%s (coordinates 1 and 2)', titleText);
        end
        title(ax, titleText, 'Interpreter', 'none');
    end

    axis(ax,'off');

    exportgraphics(fig, outputFile, 'Resolution', 300);
end


function pairs = call_algorithm(algorithmID, points)
	% Every algorithm returns an m-by-2 matrix of row-index pairs; m may be 0
	% (no pair) or greater than 1 (the Pareto front).
	% Parameters from git-repo-code/Mainprog.m (centrality: distance to the mean)

	% Algorithm parameters
	numPoints = size(points, 1);
	kCentralPoints = min(10, numPoints); % Alg 1a, 1b, 1c (nodes)
	neighbourCount = min(4, numPoints-1); % Alg 1c
	distanceWeightLambda = 0.5; % Alg 2
	centralityConstraintTau = (max(points(:,1)) - min(points(:,1))); % Alg 3

	switch algorithmID
		case '1a', pairs = alg_1a_centrality_filter_closest_pair(points, kCentralPoints);
		case '1b', pairs = alg_1b_geometric_median_pair(points, kCentralPoints);
		case '1c', pairs = alg_1c_graph_based_pair(points, kCentralPoints, neighbourCount);
		case '2'
			[pairs, ~] = alg_2_weighted_1_opt_front(points);
			pairs = unique(pairs, 'rows', 'stable');
		case '3',  pairs = alg_3_constraint_based(points, centralityConstraintTau);
		case '4'
			paretoPairs = alg_4_pareto_front_pairs(points);
			pairs = paretoPairs(:, 1:2);
		case '5',  pairs = alg_5_proposed(points);
		otherwise, error('Unknown algorithm %s', algorithmID);
	end
end


function ensure_directory(path)
    if ~exist(path, 'dir')
        mkdir(path);
    end
end


function points = generate_random_points(nPoints, seed)
	previousRng = rng;
	cleanup = onCleanup(@() rng(previousRng)); %#ok<NASGU>
	rng(double(seed), 'twister');
	points = rand(nPoints, 2) * 1000;
end


function [pairs, runtime] = run_algorithm_on_points(algorithmID, points)
	pairs = zeros(0, 2);
	t0 = tic;
	try
		pairs = call_algorithm(algorithmID, points);
	catch err
		fprintf('ERROR: %s\n', getReport(err));
	end
	runtime = toc(t0);
end