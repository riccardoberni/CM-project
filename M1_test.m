clear
fprintf("\n--- M1-A1 experiments on synthetic datasets ---\n");
rng(42);

% Folder with file .mat
dataset_folder = 'datasets/syntethic-datasets';
files = dir(fullfile(dataset_folder, 'dataset_N*_d*.mat'));

% Net parameters
numUnits = 100;
actFunc = actfunctions.sigmoid;
% Optimized Hyper-parameters
paramFile = 'M1_bestParams.mat';
if exist(paramFile, 'file')
    load(paramFile, 'bestParams');
    lr = bestParams.learningRate;
    beta = bestParams.beta;
    lambda = bestParams.lambda;
    fprintf("Loaded best hyperparameters from file.\n");
else
    error('bestParams file not found. Run grid search first.');
end

dims = []; Ns = [];
times_sgd = []; times_lasso = [];
mse_sgd = []; mse_lasso = [];

% Loop on all files
for f = 1:length(files)
    % extract ds dimensions from file name (es. dataset_N1000_d20.mat)
    tokens = regexp(files(f).name, 'dataset_N(\d+)_d(\d+)\.mat', 'tokens');
    N = str2double(tokens{1}{1});
    d = str2double(tokens{1}{2});
    dims(end+1) = d;
    Ns(end+1) = N;

    file_path = fullfile(dataset_folder, files(f).name);
    fprintf("\n==> File: %s\n", files(f).name);

    % Load data
    load(file_path, 'trainX', 'trainY', 'validX', 'validY');

    [trainX, mu, sigma] = zscore(trainX);
    sigma(sigma == 0) = 1; % Evita divisioni per 0
    validX = (validX - mu) ./ sigma; 
    
    inputSize = size(trainX, 2);
    outputSize = size(trainY, 2);

    % --- SGD ---
    optim_sgd = SGD(lambda, beta, lr);
    net_l1_sgd = ELM(inputSize, numUnits, outputSize, actFunc, optim_sgd);
    tic;
    net_l1_sgd = net_l1_sgd.fit(trainX, trainY);
    trainTime_sgd = toc;
    predY_sgd = net_l1_sgd.predict(validX);
    err_sgd = metrics.mse.func(predY_sgd, validY);

    fprintf("--- SGD ---\n");
    fprintf("Training time: %.4f sec\n", trainTime_sgd);
    fprintf("MSE_x: %.3f\n", err_sgd(1));
    fprintf("MSE_y: %.3f\n", err_sgd(2));
    fprintf("MSE_z: %.3f\n", err_sgd(3));
    times_sgd(end+1) = trainTime_sgd;
    mse_sgd(end+1, :) = err_sgd;

    % --- LASSO ---
    tic;
    B = zeros(inputSize, outputSize);
    Intercept = zeros(1, outputSize);
    for i = 1:outputSize
        [B_tmp, FitInfo] = lasso(trainX, trainY(:, i), 'Lambda', lambda);
        B(:, i) = B_tmp;
        Intercept(i) = FitInfo.Intercept;
    end
    trainTime_lasso = toc;
    predY_lasso = validX * B + Intercept;
    err_lasso = mean((predY_lasso - validY).^2, 1);

    fprintf("--- LASSO ---\n");
    fprintf("Training time: %.4f sec\n", trainTime_lasso);
    fprintf("MSE_x: %.3f\n", err_lasso(1));
    fprintf("MSE_y: %.3f\n", err_lasso(2));
    fprintf("MSE_z: %.3f\n", err_lasso(3));
    times_lasso(end+1) = trainTime_lasso;
    mse_lasso(end+1, :) = err_lasso;
end

resultsFile = 'M1_results.mat';
save(resultsFile, 'dims', 'Ns', 'mse_sgd', 'mse_lasso', 'times_sgd', 'times_lasso');
fprintf("Results saved to %s\n", resultsFile);
