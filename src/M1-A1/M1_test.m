clear
rng(42);

% File to save the output
logFile = fopen('results/M1-test_output.txt', 'w');

params = extract_params();

% Fixed ELM parameters
numUnits = params.numUnits;
actFunc = actfunctions.tanh;

% Fixed hyper-parameters
lambda = params.lambda;
maxIter = params.maxIter;

% Run grid search?
if params.gs == 1
  M1_gs(lambda);
  % Tuned hyper-parameters
  load('src/M1-A1/gridSearch/M1_bestParams.mat', 'bestParams');
  beta = bestParams.beta;
  lr = bestParams.lr;  
else
  % Fixed hyper-parameters
  beta = params.beta;
  lr = params.lr;
end
fprintf(logFile, "Best params: \n  beta=%.2e\n  lr=%.2e\n", beta, lr);

% Results inizialization
dims = []; Ns = [];
residual_sgd = []; residual_lasso = [];
residual_relerr_sgd = []; residual_relerr_lasso = [];
times_sgd = []; times_lasso = [];

% Results table
results = table('Size', [0, 7], ...
               'VariableTypes', {'double', 'double', 'string', 'double', 'double', 'double', 'double'}, ...
               'VariableNames', {'N', 'd', 'Method','Residual','RelError', 'W2Norm', 'Time'});

% optimizers
optim_sgd = SGD(lambda, beta, lr, maxIter);
% laso_solv = LassoSolver(lambda);

% Datasets 
%dataset_folder = 'datasets/syntethic-datasets';
dataset_folder = 'datasets/easy-datasets';
files = dir(fullfile(dataset_folder, 'dataset_N*_d*.mat'));

msg = sprintf("\n--- M1-A1 experiments on synthetic datasets ---");
fprintf(msg); fprintf(logFile, msg);
for f = 1:length(files)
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
    [net_sgd, stats] = net_sgd.fit(X, Y);
    trainTime_sgd = toc;

    W2 = net_sgd.W2;
    % Soglia per definire "zero"
    threshold = 1e-4;
    
    % Conta quanti elementi sono minori della soglia (in valore assoluto)
    num_near_zero = sum(abs(W2(:)) < threshold);
    
    % Totale elementi
    total_elements = numel(W2);
    
    % Percentuale di pesi quasi nulli
    sparsity = num_near_zero / total_elements;
    
    fprintf("\n→ Sparsity di W2: %.2f%%\n", sparsity * 100);
    fprintf(logFile, "\n→ Sparsity di W2: %.2f%%\n", sparsity * 100);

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

    figure;
    semilogy(stats.error_trace);
    xlabel('Iteration');
    ylabel('Rel Error (log)');
    title(sprintf('SGD convergence for n=%d an d=%d', N , d));
    grid on;

    % === Metodo LASSO ===
    tStart = tic;
    
    % lasso() restituisce una matrice W_lasso (colonne per ogni valore di lambda)
    [W_lasso, Stats] = lasso(X, Y, 'Lambda', lambda, 'Standardize', false);
    W_lasso = W_lasso(:, 1);  % prendiamo solo la soluzione corrispondente al lambda specificato
    
    tLasso = toc(tStart);
    
    % Predizione e metriche
    Y_lasso = X * W_lasso;
    residualLasso = norm(X * W_lasso - Y)^2;
    relErrorLasso = norm(Y_lasso - Y) / norm(Y);
    normLasso = norm(W_lasso);
    sparsityLasso = 100 * sum(W_lasso == 0) / length(W_lasso);
    
    fprintf('→ Sparsity di W2 (LASSO): %.2f%%\n', sparsityLasso);
    
    % Aggiungi risultati alla tabella
    results(end+1, :) = {N, d, 'LASSO', residualLasso, relErrorLasso, normLasso, tLasso};
end

save(fullfile('results', 'M1_results.mat'), ...
    'dims', 'Ns', 'numUnits', ...
    'residual_sgd', 'residual_relerr_sgd', 'times_sgd', ...
    'residual_lasso', 'residual_relerr_lasso', 'times_lasso', ...
    'results');

fprintf("\n\nnumUnits: %d\n", numUnits);
fprintf("maxIter: %d\n", maxIter);
fprintf("lambda: %.6e\n", lambda);
fprintf("beta: %.2f\n", beta);
fprintf("lr: %.5f\n", lr);
fprintf(logFile,"\nnumUnits: %d\n", numUnits);
fprintf(logFile, "maxIter: %d\n", maxIter);
fprintf(logFile,"lambda: %.2e\n", lambda);
fprintf(logFile,"beta: %.2f\n", beta);
fprintf(logFile,"lr: %.5f\n", lr);
fprintf("\n=== RESULTS ===\n");
disp(results);
fprintf(logFile, "\n=== RESULTS ===\n");
header = sprintf('%6s\t%4s\t%8s\t%10s\t%10s\t%10s\t%8s', ...
    'N', 'd', 'Method', 'Residual', 'RelError', 'W2Norm', 'Time');
fprintf(logFile, '%s\n', header);
for i = 1:height(results)
    fprintf(logFile, '%6d\t%4d\t%8s\t%10.4f\t%10.5f\t%10.4f\t%8.4f\n', ...
        results.N(i), results.d(i), results.Method{i}, ...
        results.Residual(i), results.RelError(i), ...
        results.W2Norm(i), results.Time(i));
end
fprintf("✅ Results saved in src/M1-A1/M1_results.mat\n\n");
fclose(logFile);
