[X, Y, testX, testY] = load_cup('datasets/ml-cup/ML-CUP24-TR.csv');

trainX = X(1:150, :);
trainY = Y(1:150, :);
validX = X(151:end, :);
validY = Y(151:end, :);

% Net params
inputSize = size(X, 2);
numUnits = 100;
outputSize = size(Y, 2);
actFunc = actfunctions.relu;

% --- Test con SGD ---
lambda = 1e-4;
beta = 0.95; 
optim_sgd = SGD(lambda, beta);
net_sgd = ELM(inputSize, numUnits, outputSize, actFunc, optim_sgd);
tic;
net_sgd = net_sgd.fit(trainX, trainY);
trainTime_sgd = toc;
predY_sgd = net_sgd.predict(validX);
err_sgd = metrics.mse.func(predY_sgd, validY);
fprintf("SGD - Training time: %.4f sec | MSE: %.3f\n", trainTime_sgd, err_sgd);

% --- Test con A \ b ---
tic;
W_ls = trainX \ trainY;
trainTime_ls = toc;
predY_ls = validX * W_ls;
err_ls = metrics.mse.func(predY_ls, validY);
fprintf("A\\b - Training time: %.4f sec | MSE: %.3f\n", trainTime_ls, err_ls);

% --- Test con QRSolver ---
lambda = 0.01;
optim_qr = QRSolver(lambda);
net_qr = ELM(inputSize, numUnits, outputSize, actFunc, optim_qr);
tic;
net_qr = net_qr.fit(trainX, trainY);
trainTime_qr = toc;
predY_qr = net_qr.predict(validX);
err_qr = metrics.mse.func(predY_qr, validY);
fprintf("QR - Training time: %.4f sec | MSE: %.3f\n", trainTime_qr, err_qr);


figure;

% --- Plot confronto predizioni ---
subplot(2,1,1);
scatter(validY(:,1), predY_sgd(:,1), 'r', 'filled'); hold on;
scatter(validY(:,1), predY_ls(:,1), 'b');
scatter(validY(:,1), predY_qr(:,1), 'g');
plot(validY(:,1), validY(:,1), 'k--'); % Linea perfetta y=x
xlabel('Validation Y');
ylabel('Predicted Y');
legend('SGD', 'A\\b', 'QR');
title('Comparison of ELM with SGD, A\\b, and QR');
grid on;

% --- Error plot per vedere la differenza tra metodi ---
subplot(2,1,2);
plot(abs(predY_sgd - validY), 'r'); hold on;
plot(abs(predY_ls - validY), 'b');
plot(abs(predY_qr - validY), 'g');
legend('SGD', 'A\\b', 'QR');
xlabel('Sample Index');
ylabel('Absolute Error');
title('Absolute Error per Sample');
grid on;

figure;

% --- Scatter separato QR vs A\b ---
subplot(2,1,1);
scatter(validY(:,1), predY_qr(:,1), 'g', 'filled'); hold on;
scatter(validY(:,1), predY_ls(:,1), 'b');
plot(validY(:,1), validY(:,1), 'k--'); % Linea perfetta y=x
xlabel('Validation Y');
ylabel('Predicted Y');
legend('QR', 'A\\b');
title('QR vs A\\b');
grid on;

% --- Scatter separato SGD vs A\b ---
subplot(2,1,2);
scatter(validY(:,1), predY_sgd(:,1), 'r', 'filled'); hold on;
scatter(validY(:,1), predY_ls(:,1), 'b');
plot(validY(:,1), validY(:,1), 'k--');
xlabel('Validation Y');
ylabel('Predicted Y');
legend('SGD', 'A\\b');
title('SGD vs A\\b');
grid on;

