clear
fprintf("\n--- M2-A2 experiments on synthetic datasets ---\n");
rng(42);

% Folder with .mat datasets
dataset_folder = 'datasets/syntethic-datasets';
files = dir(fullfile(dataset_folder, 'dataset_N*_d*.mat'));

% Net parameters
numUnits = 100;
actFunc = actfunctions.sigmoid;

% Load optimized hyperparameter
paramFile = 'M2_bestParams.mat';
if exist(paramFile, 'file')
    load(paramFile, 'bestParams');
    lambda = bestParams.lambda;
    fprintf("Loaded best hyperparameters from file.\n");
else
    error('bestParams file not found. Run grid search first.');
end

dims = []; Ns = [];
times_qr = []; times_qp = [];
objectives_qr = []; objectives_qp = [];
residuals_qr = []; residuals_backslash = [];
mse_qr = [];

% Loop over datasets
for f = 1:length(files)
    % Estrai N e d dal nome file
    tokens = regexp(files(f).name, 'dataset_N(\d+)_d(\d+)\.mat', 'tokens');
    N = str2double(tokens{1}{1});
    d = str2double(tokens{1}{2});
    dims(end+1) = d;
    Ns(end+1) = N;

    file_path = fullfile(dataset_folder, files(f).name);
    fprintf("\n==> File: %s\n", files(f).name);

    % Load data
    load(file_path, 'trainX', 'trainY', 'validX', 'validY');

    % Standardizzazione
    [trainX, mu, sigma] = zscore(trainX);
    sigma(sigma == 0) = 1;
    validX = (validX - mu) ./ sigma;

    inputSize = size(trainX, 2);
    outputSize = size(trainY, 2);

    % --- QRSolver ---
    optim_qr = QRSolver(lambda);
    net_qr = ELM(inputSize, numUnits, outputSize, actFunc, optim_qr);
    tic;
    net_qr = net_qr.fit(trainX, trainY);
    trainTime_qr = toc;
    predY_qr = net_qr.predict(validX);
    err_qr = metrics.mse.func(predY_qr, validY);
    predY_qr_train = net_qr.predict(trainX);
    objective_qr = sum(vecnorm(predY_qr_train - trainY, 2, 1).^2);

    fprintf("--- QR ---\n");
    fprintf("Training time: %.4f sec\n", trainTime_qr);
    fprintf("MSE_x: %.3f | MSE_y: %.3f | MSE_z: %.3f\n", err_qr(1), err_qr(2), err_qr(3));
    fprintf("Objective function value: %.6f\n", objective_qr);

    times_qr(end+1) = trainTime_qr;
    mse_qr(end+1, :) = err_qr;
    objectives_qr(end+1) = objective_qr;

    % --- quadprog ---
    H = double(trainX' * trainX + lambda * eye(size(trainX,2)));
    Aeq = []; beq = []; lb = []; ub = [];
    X0 = zeros(size(H,1), 1, 'double');
    options = optimoptions('quadprog', 'Display', 'off');
    w_qp = zeros(size(H,1), outputSize);
    objective_qp = 0;

    tic;
    for i = 1:outputSize
        f_qp = double(-trainX' * trainY(:,i));
        w_qp(:,i) = quadprog(H, f_qp, [], [], Aeq, beq, lb, ub, X0, options);
        objective_qp = objective_qp + norm(trainX * w_qp(:,i) - trainY(:,i))^2;
    end
    trainTime_qp = toc;

    fprintf("--- QuadProg ---\n");
    fprintf("Training time: %.4f sec\n", trainTime_qp);
    fprintf("Objective function value: %.6f\n", objective_qp);

    times_qp(end+1) = trainTime_qp;
    objectives_qp(end+1) = objective_qp;

    % --- Residuals comparison ---
    residual_qr = norm(trainY - predY_qr_train);
    w_b = trainX \ trainY;
    pred_b = trainX * w_b;
    residual_b = norm(trainY - pred_b);

    fprintf("--- Residuals ---\n");
    fprintf("Residual (QR): %.3f\n", residual_qr);
    fprintf("Residual (A \\ b): %.3f\n", residual_b);

    residuals_qr(end+1) = residual_qr;
    residuals_backslash(end+1) = residual_b;
end

% Save all results
resultsFile = 'M2_results.mat';
save(resultsFile, 'dims', 'Ns', ...
    'times_qr', 'times_qp', ...
    'objectives_qr', 'objectives_qp', ...
    'residuals_qr', 'residuals_backslash', ...
    'mse_qr');

fprintf("\nAll results saved to %s\n", resultsFile);
