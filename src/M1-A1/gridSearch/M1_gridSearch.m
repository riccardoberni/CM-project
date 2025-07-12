clear
rng(42);

% Plot folder
if ~exist('src/M1-A1/plots', 'dir')
    mkdir('src/M1-A1/plots');
end

% File to save the output
logFile = fopen('src/M1-A1/gridSearch/gs_summary.txt', 'w');
msg = sprintf("--- M1-A1 param tuning on fixed problem ---\n");
fprintf(msg); fprintf(logFile, msg);

% Representative dataset for tuning
datasetFile = 'datasets/syntethic-datasets/dataset_N1000_d50.mat';

% Data loader
load(datasetFile, 'X', 'Y');
X = zscore(X);  % standardization
[N, d] = size(X);
[~, m] = size(Y);

% Net fixed parameters
numUnits = 100;
actFunc = actfunctions.sigmoid;
lambda = 1e-5;

% Hyper-parameters values
betas = [0.5, 0.6, 0.65, 0.7, 0.8, 0.9];
lrs = [1e-4, 1e-3, 1e-2];

bestParams = struct();
bestScore = Inf;

% Loop tuning
for beta = betas
    for lr = lrs
        % Net and optimizer inizialization
        optim_sgd = SGD(lambda, beta, lr);
        net_l1_sgd = ELM(d, numUnits, m, actFunc, optim_sgd);

        % Time metric
        tic;
        [net_l1_sgd, stats] = net_l1_sgd.fit(X, Y);  
        elapsed = toc;

        % Prediction
        predY = net_l1_sgd.predict(X);

        % Relative error computation
        residual = Y - predY;
        rel_err = norm(residual, 'fro') / norm(Y, 'fro');

        % Save if it is the best 
        score = rel_err; 
        if score < bestScore
            bestScore = score;
            bestParams.learningRate = lr;
            bestParams.beta = beta;
            bestParams.lambda = lambda;
            bestParams.rel_err = rel_err;
            bestParams.time = elapsed;
            bestParams.iterations = stats.iterations;
            bestParams.ErrorTrace = stats.error_trace;
        end

        msg = sprintf("lr=%.0e, beta=%.2f -> rel_err=%.4e, time=%.2fs\n", ...
          lr, beta, rel_err, elapsed);
        fprintf(msg); fprintf(logFile, msg);

    end
end

% Result
fprintf("\nBest parameters found:\n");
fprintf("Learning Rate: %.1e\n", bestParams.learningRate);
fprintf("Beta: %.2f\n", bestParams.beta);
fprintf("Lambda: %.1e\n", bestParams.lambda);
fprintf("Relative Error: %.2e\n", bestParams.rel_err);
fprintf("Time: %.2fs\n", bestParams.time);
fprintf("Iterations: %d\n", bestParams.iterations);

fprintf(logFile, "\nBest parameters found:\n");
fprintf(logFile, "Learning Rate: %.1e\n", bestParams.learningRate);
fprintf(logFile, "Beta: %.2f\n", bestParams.beta);
fprintf(logFile, "Lambda: %.1e\n", bestParams.lambda);
fprintf(logFile, "Relative Error: %.2e\n", bestParams.rel_err);
fprintf(logFile, "Time: %.2fs\n", bestParams.time);
fprintf(logFile, "Iterations: %d\n", bestParams.iterations);

fclose(logFile);

plot(bestParams.ErrorTrace);
xlabel('Iteration');
ylabel('Relative Error');
title('DSM Convergence');
grid on;
saveas(gcf, fullfile("src/M1-A1/plots/", 'DSM_convergence.png'));

save('src/M1-A1/gridSearch/M1_bestParams.mat', 'bestParams');
