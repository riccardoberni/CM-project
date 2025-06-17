clear
fprintf("--- M1-A1 param tuning on fixed problem ---\n");

% Dataset rappresentativo per tuning
datasetFile = 'datasets/syntethic-datasets/dataset_N1000_d50.mat';

% Caricamento dati
load(datasetFile, 'X', 'Y');
X = zscore(X);  % standardizzazione
[N, d] = size(X);
[~, m] = size(Y);

% Parametri rete
numUnits = 100;
actFunc = actfunctions.sigmoid;
lambda = 1e-5;

% Parametri da testare
betas = [0.5, 0.6, 0.65, 0.7, 0.8, 0.9];
lrs = [1e-4, 1e-3, 1e-2];

% Variabile per salvare la combinazione migliore
bestParams = struct();
bestScore = Inf;

% Loop tuning
for beta = betas
    for lr = lrs
        % Inizializza rete e ottimizzatore
        optim_sgd = SGD(lambda, beta, lr);
        net_l1_sgd = ELM(d, numUnits, m, actFunc, optim_sgd);

        % Misura tempo
        tic;
        [net_l1_sgd, stats] = net_l1_sgd.fit(X, Y);  
        elapsed = toc;

        % Predizione
        predY = net_l1_sgd.predict(X);

        % Calcolo errore relativo
        residual = Y - predY;
        rel_err = norm(residual, 'fro') / norm(Y, 'fro');

        % Salvataggio se migliore
        score = rel_err;  % oppure anche: score = rel_err * elapsed;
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

        fprintf("lr=%.0e, beta=%.2f -> rel_err=%.4e, time=%.2fs\n", ...
            lr, beta, rel_err, elapsed);
    end
end

% Risultato
fprintf("\nBest parameters found:\n");
fprintf("Learning Rate: %.1e\n", bestParams.learningRate);
fprintf("Beta: %.2f\n", bestParams.beta);
fprintf("Lambda: %.1e\n", bestParams.lambda);
fprintf("Relative Error: %.2e\n", bestParams.rel_err);
fprintf("Time: %.2fs\n", bestParams.time);
fprintf("Iterations: %d\n", bestParams.iterations);

plot(bestParams.ErrorTrace);
xlabel('Iteration');
ylabel('Relative Error');
title('DSM Convergence');
grid on;

% Salva su file
save('M1-A1/M1_bestParams.mat', 'bestParams');
