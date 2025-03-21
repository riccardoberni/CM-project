fprintf("--- M1-A1 experiments ---\n")
rng(42);

% Caricamento dei dataset -------------------------------------------------
[X, Y, testX, testY] = load_cup('datasets/ml-cup/ML-CUP24-TR.csv');

trainX = X(1:150, :);
trainY = Y(1:150, :);
validX = X(151:end, :);
validY = Y(151:end, :);

% Net params --------------------------------------------------------------
inputSize = size(X, 2);
numUnits = 100;
outputSize = size(Y, 2);
actFunc = actfunctions.relu;
lambda = 1e-6;
beta = 0.95;

% M1 experiments ----------------------------------------------------------
% --- Test con SGD ---
optim_sgd = SGD(lambda, beta);
net_l1_sgd = ELM(inputSize, numUnits, outputSize, actFunc, optim_sgd);
tic;
net_l1_sgd = net_l1_sgd.fit(trainX, trainY);
trainTime_sgd = toc;
predY_sgd = net_l1_sgd.predict(validX);
err_sgd = metrics.mse.func(predY_sgd, validY);
fprintf("\n--- SGD test ---\n")
fprintf('Training time: %.4f sec\n', trainTime_sgd);
fprintf("MSE_x: %.3f\n",err_sgd(1));
fprintf("MSE_y: %.3f\n",err_sgd(2));
fprintf("MSE_z: %.3f\n\n",err_sgd(3));

% --- Test con LASSO ---
tic;
B = zeros(inputSize, outputSize);
Intercept = zeros(1, outputSize);

for i = 1:outputSize
    [B_tmp, FitInfo] = lasso(trainX, trainY(:, i), 'Lambda', lambda);
    B(:, i) = B_tmp;  
    Intercept(i) = FitInfo.Intercept;
end

trainTime_lasso = toc;

% Predizione sui dati di validazione
predY_lasso = validX * B + Intercept;

% Calcolo dell'errore MSE
err_lasso = mean((predY_lasso - validY).^2, 1);

fprintf("--- LASSO test ---\n");
fprintf('Training time: %.4f sec\n', trainTime_lasso);
fprintf("MSE_x: %.3f\n", err_lasso(1));
fprintf("MSE_y: %.3f\n", err_lasso(2));
fprintf("MSE_z: %.3f\n\n", err_lasso(3));


% methods = {'SGD', 'Lasso'};
% MSE_values = [err_sgd; err_lasso]; % Matrice 2x3 con MSE_x, MSE_y, MSE_z
% figure;
% bar(MSE_values);
% set(gca, 'xticklabel', methods);
% legend({'MSE_x', 'MSE_y', 'MSE_z'}, 'Location', 'northwest');
% ylabel('Mean Squared Error');
% title('Confronto tra SGD e Lasso');
% grid on;


