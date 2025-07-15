clear
rng(42);

% Dataset di riferimento per tuning
dataset_folder = 'syntethic-datasets';
files = dir(fullfile(dataset_folder, 'dataset_N*_d*.mat'));

% Parametri ELM fissi
numUnits = 100;
actFunc = actfunctions.sigmoid;
lambda = 1e-5;

% Griglia di iperparametri
beta_values = [0.1, 0.3, 0.5, 0.7, 0.9];
lr_values   = [1e-4, 1e-3, 1e-2, 1e-1];

% Inizializza risultati
results = table('Size', [0 5], ...
    'VariableTypes', {'double', 'double', 'double', 'double', 'double'}, ...
    'VariableNames', {'Beta', 'LR', 'AvgResidual', 'AvgRelError', 'AvgTime'});

for b = 1:length(beta_values)
    for l = 1:length(lr_values)
        beta = beta_values(b);
        lr = lr_values(l);

        residuals = []; rel_errors = []; times = [];

        for f = 1:length(files)
            tokens = regexp(files(f).name, 'dataset_N(\d+)_d(\d+)\.mat', 'tokens');
            N = str2double(tokens{1}{1});
            d = str2double(tokens{1}{2});
            file_path = fullfile(dataset_folder, files(f).name);
            load(file_path, 'X', 'Y');

            % Normalizzazione
            [X, muX, sigmaX] = zscore(X); sigmaX(sigmaX == 0) = 1;
            [Y, muY, sigmaY] = zscore(Y); sigmaY(sigmaY == 0) = 1;

            % Costruisci ELM con ottimizzatore SGD
            optim_sgd = SGD(lambda, beta, lr);
            net = ELM(size(X,2), numUnits, size(Y,2), actFunc, optim_sgd);

            % Addestramento
            tic;
            net = net.fit(X, Y);
            train_time = toc;

            predY = net.predict(X);
            res = norm(predY - Y, 'fro');
            rel_err = res / norm(Y, 'fro');

            residuals(end+1) = res;
            rel_errors(end+1) = rel_err;
            times(end+1) = train_time;
        end

        % Aggiungi media dei risultati
        results = [results; {
            beta, lr, ...
            mean(residuals), mean(rel_errors), mean(times)
        }];
    end
end

% Trova i migliori parametri (minimo errore relativo)
[~, bestIdx] = min(results.AvgRelError);
bestParams = struct(...
    'beta', results.Beta(bestIdx), ...
    'lr', results.LR(bestIdx));

% Salva i risultati
save('src/M1-A1/gridSearch/M1_bestParams.mat', 'bestParams', 'results');

disp("🔍 Grid Search conclusa. Migliori parametri trovati:");
disp(bestParams)
