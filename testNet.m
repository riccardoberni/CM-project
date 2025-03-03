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
optim = SGD();
%optim = QRSolver(0.01);
net = ELM(inputSize, numUnits, outputSize, actFunc, optim);

% Fitting the net
net = net.fit(trainX, trainY);

% Valid the net
predY = net.predict(validX);
disp(predY)
err = metrics.mse.func(predY, validY);
fprintf("Mean square error: %.3f\n", err);