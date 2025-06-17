clear;
fprintf("\n--- M2-A2 experiments on synthetic datasets ---\n");
rng(42);

dataset_folder = 'datasets/syntethic-datasets';
files = dir(fullfile(dataset_folder, 'dataset_N*_d*.mat'));

% Parametri ELM fissi
numUnits = 100;
actFunc = actfunctions.sigmoid;

% Iperparametri fissi
lambda = 1e-4;

% Inizializzazione risultati
dims = []; Ns = [];
residual_qr = []; residual_backslash = [];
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

    fprintf("--- QR ---\n");
    fprintf("Residual: %.4e\n", res_qr);
    fprintf("Relative error: %.4e\n", rel_err_qr);

    residual_qr(end+1) = res_qr;
    residual_relerr_qr(end+1) = rel_err_qr;
    times_qr(end+1) = trainTime_qr;

    % --- A \ b (MATLAB backslash) ---
    H = net_qr.input2hidden(X);
    tic;
    W2_b = H \ Y;
    trainTime_b = toc;

    predY_b = H * W2_b;
    res_b = norm(predY_b - Y, 'fro');
    rel_err_b = res_b / norm(Y, 'fro');

    fprintf("--- Backslash (\\) ---\n");
    fprintf("Residual: %.4e\n", res_b);
    fprintf("Relative error: %.4e\n", rel_err_b);

    residual_backslash(end+1) = res_b;
    residual_relerr_backslash(end+1) = rel_err_b;
    times_backslash(end+1) = trainTime_b;
end

save(fullfile('M2-A2', 'M2_results.mat'), ...
    'dims', 'Ns', ...
    'residual_qr', 'residual_relerr_qr', 'times_qr', ...
    'residual_backslash', 'residual_relerr_backslash', 'times_backslash');

fprintf("✅ Results saved in M2-A2/M2_results.mat\n");
