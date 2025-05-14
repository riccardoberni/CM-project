clear
fprintf("--- M1-A1 grid search on multiple syntethic datasets ---\n");

% Lista di dataset rappresentativi per la grid search
datasetFiles = {
    'datasets/syntethic-datasets/dataset_N100_d5.mat', ...
    'datasets/syntethic-datasets/dataset_N1000_d50.mat', ...
    'datasets/syntethic-datasets/dataset_N10000_d500.mat', ...
    'datasets/syntethic-datasets/dataset_N1000_d500.mat'
};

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
fprintf("\nRunning grid search loop\n");
for lr = learningRates
    for beta = betas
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
                optim_sgd = SGD(lambda, beta, lr);
                net_l1_sgd = ELM(inputSize, numUnits, outputSize, actFunc, optim_sgd);
                net_l1_sgd = net_l1_sgd.fit(trainX, trainY);
                predY_sgd = net_l1_sgd.predict(validX);
                err_sgd = metrics.mse.func(predY_sgd, validY);

                mseList(end+1) = mean(err_sgd);  % Accumula MSE medio
            end

            avgMSE = mean(mseList);  % MSE medio su tutti i dataset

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
fprintf("Beta: %.4f\n", bestParams.beta);
fprintf("Lambda: %.6f\n", bestParams.lambda);

% Salva i parametri migliori
save('M1-A1/M1_bestParams.mat', 'bestParams');
