clear;
rng(42);

% File to save the output
logFile = fopen('M2-A2/M2-test_output.txt', 'w');
fprintf("\n--- M2-A2 experiments on synthetic datasets ---\n");
fprintf(logFile, "\n--- M2-A2 experiments on synthetic datasets ---\n");

dataset_folder = 'datasets/syntethic-datasets';
files = dir(fullfile(dataset_folder, 'dataset_N*_d*.mat'));

% Fixed ELM parameters
numUnits = 100;
actFunc = actfunctions.sigmoid;

% Fixed hyper-parameters
lambda = 1e-5;

% Results inizialization
dims = []; Ns = [];
residual_qr = []; residual_backslash = [];
residual_grad_qr = []; residual_grad_backslash = [];
residual_relerr_qr = []; residual_relerr_backslash = [];
times_qr = []; times_backslash = [];

for f = 1:length(files)
    tokens = regexp(files(f).name, 'dataset_N(\d+)_d(\d+)\.mat', 'tokens');
    N = str2double(tokens{1}{1});
    d = str2double(tokens{1}{2});
    dims(end+1) = d;
    Ns(end+1) = N;

    file_path = fullfile(dataset_folder, files(f).name);
    fprintf("\n==> File: %s\n", files(f).name);
    load(file_path, 'X', 'Y');

    % Normalizzazione
    [X, mu, sigma] = zscore(X);
    sigma(sigma == 0) = 1;

    inputSize = size(X, 2);
    outputSize = size(Y, 2);

    % --- QR ---
    optim_qr = QRSolver(lambda);
    net_qr = ELM(inputSize, numUnits, outputSize, actFunc, optim_qr);
    tic;
    net_qr = net_qr.fit(X, Y);
    trainTime_qr = toc;

    predY_qr = net_qr.predict(X);
    res_qr = norm(predY_qr - Y, 'fro');
    rel_err_qr = res_qr / norm(Y, 'fro');

    % Residuo gradiente: ||Hᵗ(HW - Y)|| (deve tendere a zero)
    H_qr = net_qr.input2hidden(X);
    r_grad_qr = norm(H_qr' * (H_qr * net_qr.W2 - Y), 'fro');

    fprintf("--- QR ---\n");
    fprintf("Residual: %.4e\n", res_qr);
    fprintf("Relative error: %.4e\n", rel_err_qr);
    fprintf("Gradient residual: %.4e\n", r_grad_qr);
    fprintf("Training time: %.4e\n", trainTime_qr);
    fprintf(logFile, "--- QR ---\n");
    fprintf(logFile, "Residual: %.4e\n", res_qr);
    fprintf(logFile, "Relative error: %.4e\n", rel_err_qr);
    fprintf(logFile, "Gradient residual: %.4e\n", r_grad_qr);
    fprintf(logFile, "Training time: %.4e\n", trainTime_qr);

    residual_qr(end+1) = res_qr;
    residual_relerr_qr(end+1) = rel_err_qr;
    residual_grad_qr(end+1) = r_grad_qr;
    times_qr(end+1) = trainTime_qr;

    % --- Backslash risolvendo problema regolarizzato ---
    H = H_qr; % stesso hidden layer
    Ahat = [H; sqrt(lambda) * eye(size(H, 2))];
    Yhat = [Y; zeros(size(H, 2), outputSize)];

    tic;
    W2_b = Ahat \ Yhat;
    trainTime_b = toc;

    predY_b = H * W2_b;
    res_b = norm(predY_b - Y, 'fro');
    rel_err_b = res_b / norm(Y, 'fro');
    r_grad_b = norm(H' * (H * W2_b - Y), 'fro');

    fprintf("--- Backslash (\\, con regolarizzazione) ---\n");
    fprintf("Residual: %.4e\n", res_b);
    fprintf("Relative error: %.4e\n", rel_err_b);
    fprintf("Gradient residual: %.4e\n", r_grad_b);
    fprintf("Training time: %.4e\n", trainTime_b);
    fprintf(logFile, "--- Backslash (\\, con regolarizzazione) ---\n");
    fprintf(logFile, "Residual: %.4e\n", res_b);
    fprintf(logFile, "Relative error: %.4e\n", rel_err_b);
    fprintf(logFile, "Gradient residual: %.4e\n", r_grad_b);
    fprintf(logFile, "Training time: %.4e\n", trainTime_b);

    residual_backslash(end+1) = res_b;
    residual_relerr_backslash(end+1) = rel_err_b;
    residual_grad_backslash(end+1) = r_grad_b;
    times_backslash(end+1) = trainTime_b;
end

save(fullfile('M2-A2', 'M2_results.mat'), ...
    'dims', 'Ns', ...
    'residual_qr', 'residual_relerr_qr', 'residual_grad_qr', 'times_qr', ...
    'residual_backslash', 'residual_relerr_backslash', 'residual_grad_backslash', 'times_backslash');

fprintf("✅ Results saved in M2-A2/M2_results.mat\n");
