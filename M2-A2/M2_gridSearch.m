clear
fprintf("\n--- M2-A2 grid search on multiple syntethic datasets ---\n");

% Lista di dataset rappresentativi per la grid search
datasetFiles = {
    'datasets/syntethic-datasets/dataset_N100_d5.mat', ...
    'datasets/syntethic-datasets/dataset_N1000_d50.mat', ...
    'datasets/syntethic-datasets/dataset_N10000_d500.mat'
};

% Parametri rete
numUnits = 100;
actFunc = actfunctions.sigmoid;
% Parametri per il grid search
lambdas = [1e-6, 1e-5, 1e-4, 1e-3];

bestMSE = Inf;  % Inizializza il miglior MSE
bestParams = struct();  % Per salvare i parametri migliori

% Loop per grid search
fprintf("\nRunning grid search loop ...\n");

for lambda = lambdas
    mseList = [];  % Lista degli MSE per ogni dataset
    for i = 1:length(datasetFiles)
        datasetFile = datasetFiles{i};          
        load(datasetFile, 'trainX', 'trainY', 'validX', 'validY');
        % Standardizzazione
        [trainX, mu, sigma] = zscore(trainX);
        sigma(sigma == 0) = 1;
        validX = (validX - mu) ./ sigma;

        inputSize = size(trainX, 2);
        outputSize = size(trainY, 2);

        % Inizializza rete e ottimizzatore
        optim_qr = QRSolver(lambda);
        net_l2_qr = ELM(inputSize, numUnits, outputSize, actFunc, optim_qr);
        net_l2_qr = net_l2_qr.fit(trainX, trainY);
        predY_qr = net_l2_qr.predict(validX);
        err_qr = metrics.mse.func(predY_qr, validY);

        mseList(end+1) = mean(err_qr);  % Accumula MSE medio
    end

    avgMSE = mean(mseList);  % MSE medio su tutti i dataset

    if avgMSE < bestMSE
        bestMSE = avgMSE;
        bestParams.lambda = lambda;
    end
end


% Visualizza i parametri migliori
fprintf("Best parameters found:\n");
fprintf("Lambda: %.6f\n", bestParams.lambda);

% Salva i parametri migliori
save('M2-A2/M2_bestParams.mat', 'bestParams');