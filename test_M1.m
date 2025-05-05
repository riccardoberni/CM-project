fprintf("--- M1-A1 grid search on dataset_N1000_d50.mat ---\n");

% Esegui grid search su un solo dataset (es. dataset_N1000_d50.mat)
datasetFile = 'datasets/syntethic-datasets/dataset_N1000_d50.mat';
load(datasetFile, 'trainX', 'trainY', 'validX', 'validY');
[trainX, mu, sigma] = zscore(trainX);
sigma(sigma == 0) = 1;
validX = (validX - mu) ./ sigma;
inputSize = size(trainX, 2);
outputSize = size(trainY, 2);

% Parametri rete
numUnits = 100;
actFunc = actfunctions.sigmoid;
% Parametri per il grid search
learningRates = [0.001, 0.01, 0.1];
betas = [0.8, 0.9, 0.95];
lambdas = [1e-6, 1e-5, 1e-4];

bestMSE = Inf;  % Inizializza il miglior MSE
bestParams = struct();  % Per salvare i parametri migliori

% Loop per grid search
for lr = learningRates
  for beta = betas
      for lambda = lambdas
          optim_sgd = SGD(lambda, beta, lr);
          net_l1_sgd = ELM(inputSize, numUnits, outputSize, actFunc, optim_sgd);
          net_l1_sgd = net_l1_sgd.fit(trainX, trainY);
          predY_sgd = net_l1_sgd.predict(validX);
          err_sgd = metrics.mse.func(predY_sgd, validY);
          
          avgMSE = mean(err_sgd);
          
          if avgMSE < bestMSE
              bestMSE = avgMSE;
              bestParams.learningRate = lr;
              bestParams.beta = beta;
              bestParams.lambda = lambda;
          end
      end
  end
end

% Visualizza i parametri migliori
fprintf("Best parameters found:\n");
fprintf("Learning Rate: %.4f\n", bestParams.learningRate);
lr = bestParams.learningRate;
fprintf("Beta: %.4f\n", bestParams.beta);
beta = bestParams.beta;
fprintf("Lambda: %.6f\n", bestParams.lambda);
lambda = bestParams.lambda;

% Ora usa i parametri ottimizzati per tutti gli altri dataset
fprintf("\n--- M1-A1 experiments on synthetic datasets ---\n");
rng(42);

% Cartella contenente i file .mat
dataset_folder = 'datasets/syntethic-datasets';
files = dir(fullfile(dataset_folder, 'dataset_N*_d*.mat'));

dims = []; Ns = [];
times_sgd = []; times_lasso = [];
mse_sgd = []; mse_lasso = [];

% Loop su tutti i file
for f = 1:length(files)
    % Estrai dimensioni dal nome file (es. dataset_N1000_d20.mat)
    tokens = regexp(files(f).name, 'dataset_N(\d+)_d(\d+)\.mat', 'tokens');
    N = str2double(tokens{1}{1});
    d = str2double(tokens{1}{2});
    dims(end+1) = d;
    Ns(end+1) = N;

    file_path = fullfile(dataset_folder, files(f).name);
    fprintf("\n==> File: %s\n", files(f).name);

    % Caricamento dati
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


