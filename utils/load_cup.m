function [trainX, trainY, testX, testY] = load_cup(filename)
  data = readmatrix(filename);
  X = data(:, 2:13);
  Y = data(:, 14:16);
  trainX = X(1:200, :);
  trainY = Y(1:200, :);
  testX = X(201:end, :);
  testY = Y(201:end, :);
end
