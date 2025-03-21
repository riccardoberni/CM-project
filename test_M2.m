fprintf("\n----- M2-A2 experiments -----\n")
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
lambda = 0.01;

% M2 experiments ----------------------------------------------------------
% --- Test con QRSolver ---
optim_qr = QRSolver(lambda);
net_qr = ELM(inputSize, numUnits, outputSize, actFunc, optim_qr);
tic;
net_qr = net_qr.fit(trainX, trainY);
trainTime_qr = toc;
predY_qr = net_qr.predict(validX);
err_qr = metrics.mse.func(predY_qr, validY);
predY_qr_train = net_qr.predict(trainX);  % Get predictions on training data
objective_qr = sum(vecnorm(predY_qr_train - trainY, 2, 1).^2);

fprintf("\n--- QR test ---\n")
fprintf('Training time: %.4f sec\n', trainTime_qr);
fprintf("MSE_x: %.3f\n",err_qr(1));
fprintf("MSE_y: %.3f\n",err_qr(2));
fprintf("MSE_z: %.3f\n",err_qr(3));
fprintf("Objective function value: %.6f\n\n", objective_qr);

% --- Confronto con quadprog ---
H = double(trainX' * trainX + lambda * eye(size(trainX,2)));
Aeq = [];
beq = [];
lb = [];
ub = [];
X0 = zeros(size(H,1), 1, 'double'); % Vettore iniziale
options = optimoptions('quadprog', 'Display', 'off');

% Inizializza la matrice delle soluzioni
w_qp = zeros(size(H,1), size(trainY,2));
objective_qp = 0;

tic;
for i = 1:size(trainY,2)
    f = double(-trainX' * trainY(:,i));  % Considera solo una colonna alla volta
    w_qp(:,i) = quadprog(H, f, [], [], Aeq, beq, lb, ub, X0, options);
    % Accumula il valore dell'obiettivo:  ||Xw - Y||^2
    objective_qp = objective_qp + norm(trainX * w_qp(:,i) - trainY(:,i))^2;
end
trainTime_qp = toc;

fprintf("--- QuadProg test ---\n");
fprintf('Training time: %.4f sec\n', trainTime_qp);
fprintf("Objective function value: %.6f\n", objective_qp);

% --- Residual comparison with A \ b---
residual_qr = trainY - net_qr.predict(trainX);
w_b = trainX \ trainY;  
pred_b = trainX * w_b;  % Predicted values from A \ b
residual_b = trainY - pred_b;  
fprintf("\n--- Residual comparison ---\n");
fprintf("Residual (QR solution): %.3f\n", norm(residual_qr));
fprintf("Residual (A \\ b solution): %.3f\n", norm(residual_b));


