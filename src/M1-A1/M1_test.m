clear
rng(42);

% File to save the output
logFile = fopen('results/M1-test_output.txt', 'w');
msg = sprintf("\n--- M1-A1 experiments on synthetic datasets ---\n");
fprintf(msg); fprintf(logFile, msg);

% Dataset 
dataset_folder = 'syntethic-datasets';
files = dir(fullfile(dataset_folder, 'dataset_N*_d*.mat'));

% Fixed ELM parameters
numUnits = 100;
actFunc = actfunctions.tanh;

% Fixed hyper-parameters
lambda = 1e-5;

% Tuned hyper-parameters
load('src/M1-A1/gridSearch/M1_bestParams.mat', 'bestParams');
beta = 0.9;
lr = 1e-02;

fprintf("numUnits: %d\n", numUnits);
fprintf("lambda: %d\n", lambda);
fprintf("beta: %d\n", beta);
fprintf("lr: %d\n", lr);
fprintf(logFile,"numUnits: %d\n", numUnits);
fprintf(logFile,"lambda: %d\n", lambda);
fprintf(logFile,"beta: %d\n", beta);
fprintf(logFile,"lr: %d\n", lr);

% Results inizialization
dims = []; Ns = [];
residual_sgd = []; residual_lasso = [];
residual_relerr_sgd = []; residual_relerr_lasso = [];
times_sgd = []; times_lasso = [];
% Results table
results = table('Size', [0, 7], ...
               'VariableTypes', {'double', 'double', 'string', 'double', 'double', 'double', 'double'}, ...
               'VariableNames', {'N', 'd', 'Method','Residual','RelError', 'W2Norm', 'Time'});

optim_sgd = SGD(lambda, beta, lr);
for f = 4:length(files)
    tokens = regexp(files(f).name, 'dataset_N(\d+)_d(\d+)\.mat', 'tokens');
    N = str2double(tokens{1}{1});
    d = str2double(tokens{1}{2});
    dims(end+1) = d;
    Ns(end+1) = N;
    
    % Dataset loader
    file_path = fullfile(dataset_folder, files(f).name);
    fprintf("\n==> File: %s", files(f).name);
    fprintf(logFile, "\n==> File: %s", files(f).name);
    load(file_path, 'X', 'Y');

    % Normalization
    [X, muX, sigmaX] = zscore(X);
    sigmaX(sigmaX == 0) = 1;
    [Y, muY, sigmaY] = zscore(Y);
    sigmaY(sigmaY == 0) = 1;

    inputSize = size(X, 2);
    outputSize = size(Y, 2);

    % ---------------------------- SGD ----------------------------
    net_sgd = ELM(inputSize, numUnits, outputSize, actFunc, optim_sgd);
    tic;
    net_sgd = net_sgd.fit(X, Y);
    trainTime_sgd = toc;

    predY_sgd = net_sgd.predict(X);
    residual_s = norm(predY_sgd - Y, 'fro');
    rel_error_s = residual_s / norm(Y, 'fro');
    
    % fprintf("\n--- SGD ---\n"); 
    % fprintf("Residual: %.4e\n", residual_s);
    % fprintf("Relative error: %.4e\n", rel_error_s);
    % fprintf("Training time: %.4e\n", trainTime_sgd);
    fprintf(logFile,"\n--- SGD ---\n");
    fprintf(logFile,"Residual: %.4e\n", residual_s);
    fprintf(logFile,"Relative error: %.4e\n", rel_error_s);
    fprintf(logFile,"Training time: %.4e\n", trainTime_sgd);

    residual_sgd(end+1) = residual_s;
    residual_relerr_sgd(end+1) = rel_error_s;
    times_sgd(end+1) = trainTime_sgd;
    results = [results; {N, d, 'SGD', residual_s, rel_error_s, norm(net_sgd.W2, 'fro'), trainTime_sgd}];

    % ---------------------------- LASSO ----------------------------
    % laso_solv = LassoSolver(lambda);
    % net_lasso = ELM(inputSize, numUnits, outputSize, actFunc, laso_solv);
    % tic;
    % net_lasso = net_lasso.fit(X,Y);
    % trainTime_lasso = toc;
    % 
    % predY_lasso = net_lasso.predict(X);
    % residual_l = norm(predY_lasso - Y, 'fro');
    % rel_error_l = residual_l / norm(Y, 'fro');

    % fprintf("--- LASSO ---\n");
    % fprintf("Residual: %.4e\n", residual_l);
    % fprintf("Relative error: %.4e\n", rel_error_l);
    % fprintf("Training time: %.4e\n", trainTime_lasso);
    % fprintf(logFile,"--- LASSO ---\n");
    % fprintf(logFile,"Residual: %.4e\n", residual_l);
    % fprintf(logFile,"Relative error: %.4e\n", rel_error_l);
    % fprintf(logFile,"Training time: %.4e\n", trainTime_lasso);
    % 
    % residual_lasso(end+1) = residual_l;
    % residual_relerr_lasso(end+1) = rel_error_l;
    % times_lasso(end+1) = trainTime_lasso;
    % results = [results; {N, d,  'LASSO', residual_l, rel_error_l, norm(net_lasso.W2, 'fro'), trainTime_lasso}];
end

fprintf("\n\n=== RESULTS ===\n");
disp(results);
fprintf(logFile, "\n=== RESULTS ===\n");
results_str = evalc('disp(results)');
fprintf(logFile, '%s\n', results_str);
fclose(logFile);

save(fullfile('results', 'M1_results.mat'), ...
    'dims', 'Ns', 'numUnits', ...
    'residual_sgd', 'residual_relerr_sgd', 'times_sgd', ...
    'residual_lasso', 'residual_relerr_lasso', 'times_lasso', ...
    'results');


fprintf("\n✅ Results saved in src/M1-A1/M1_results.mat");
