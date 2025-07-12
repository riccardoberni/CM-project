clear
rng(42);

% File to save the output
logFile = fopen('src/M1-A1/M1-test_output.txt', 'w');
msg = sprintf("--- M1-A1 experiments on synthetic datasets ---\n");
fprintf(msg); fprintf(logFile, msg);

% Dataset 
dataset_folder = 'datasets/syntethic-datasets';
files = dir(fullfile(dataset_folder, 'dataset_N*_d*.mat'));

% Fixed ELM parameters
numUnits = 100;
actFunc = actfunctions.sigmoid;

% Fixed hyper-parameters
lambda = 1e-5;

% Tuned hyper-parameters
load('src/M1-A1/gridSearch/M1_bestParams.mat', 'bestParams');
beta = bestParams.beta;
lr = bestParams.learningRate;

% Results inizialization
dims = []; Ns = [];
residual_sgd = []; residual_lasso = [];
residual_relerr_sgd = []; residual_relerr_lasso = [];
times_sgd = []; times_lasso = [];

for f = 5:length(files)
    tokens = regexp(files(f).name, 'dataset_N(\d+)_d(\d+)\.mat', 'tokens');
    N = str2double(tokens{1}{1});
    d = str2double(tokens{1}{2});
    dims(end+1) = d;
    Ns(end+1) = N;
    
    % Dataset loader
    file_path = fullfile(dataset_folder, files(f).name);
    fprintf("\n==> File: %s\n", files(f).name);
    fprintf(logFile, "\n==> File: %s\n", files(f).name);
    load(file_path, 'X', 'Y');

    % Normalization
    [X, muX, sigmaX] = zscore(X);
    sigmaX(sigmaX == 0) = 1;
    [Y, muY, sigmaY] = zscore(Y);
    sigmaY(sigmaY == 0) = 1;

    inputSize = size(X, 2);
    outputSize = size(Y, 2);

    % ---------------------------- SGD ----------------------------
    optim_sgd = SGD(lambda, beta, lr);
    net_sgd = ELM(inputSize, numUnits, outputSize, actFunc, optim_sgd);
    tic;
    net_sgd = net_sgd.fit(X, Y);
    trainTime_sgd = toc;

    predY_sgd = net_sgd.predict(X);
    residual_s = norm(predY_sgd - Y, 'fro');
    rel_error_s = residual_s / norm(Y, 'fro');
    
    fprintf("--- SGD ---\n"); 
    fprintf("Residual: %.4e\n", residual_s);
    fprintf("Relative error: %.4e\n", rel_error_s);
    fprintf("Training time: %.4e\n", trainTime_sgd);
    fprintf(logFile,"--- SGD ---\n");
    fprintf(logFile,"Residual: %.4e\n", residual_s);
    fprintf(logFile,"Relative error: %.4e\n", rel_error_s);
    fprintf(logFile,"Training time: %.4e\n", trainTime_sgd);

    residual_sgd(end+1) = residual_s;
    residual_relerr_sgd(end+1) = rel_error_s;
    times_sgd(end+1) = trainTime_sgd;

    % ---------------------------- LASSO ----------------------------
    laso_solv = LassoSolver(lambda);
    net_lasso = ELM(inputSize, numUnits, outputSize, actFunc, laso_solv);
    tic;
    net_lasso = net_lasso.fit(X,Y);
    trainTime_lasso = toc;

    predY_lasso = net_lasso.predict(X);
    residual_l = norm(predY_lasso - Y, 'fro');
    rel_error_l = residual_l / norm(Y, 'fro');

    fprintf("--- LASSO ---\n");
    fprintf("Residual: %.4e\n", residual_l);
    fprintf("Relative error: %.4e\n", rel_error_l);
    fprintf("Training time: %.4e\n", trainTime_lasso);
    fprintf(logFile,"--- LASSO ---\n");
    fprintf(logFile,"Residual: %.4e\n", residual_l);
    fprintf(logFile,"Relative error: %.4e\n", rel_error_l);
    fprintf(logFile,"Training time: %.4e\n", trainTime_lasso);

    residual_lasso(end+1) = residual_l;
    residual_relerr_lasso(end+1) = rel_error_l;
    times_lasso(end+1) = trainTime_lasso;
end

fclose(logFile);

save(fullfile('src/M1-A1', 'M1_results.mat'), ...
    'dims', 'Ns', ...
    'residual_sgd', 'residual_relerr_sgd', 'times_sgd', ...
    'residual_lasso', 'residual_relerr_lasso', 'times_lasso');

fprintf("\n✅ Results saved in src/M1-A1/M1_results.mat\n");


