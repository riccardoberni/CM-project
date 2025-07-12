clear;
rng(42);

% File to save the output
logFile = fopen('src/M2-A2/M2-test_output.txt', 'w');
fprintf("\n--- M2-A2 experiments on synthetic datasets ---\n");
fprintf(logFile, "--- M2-A2 experiments on synthetic datasets ---\n");

dataset_folder = 'datasets/syntethic-datasets';
files = dir(fullfile(dataset_folder, 'dataset_N*_d*.mat'));

% Fixed ELM parameters
numUnits = 100;
actFunc = actfunctions.sigmoid;

% Fixed hyper-parameters
lambda = 1e-5;

% Results inizialization
dims = []; Ns = [];

residual_qr = []; residual_backslash = []; residual_quadprog = [];
residual_grad_qr = []; residual_grad_backslash = []; residual_grad_quadprog = [];
reg_residual_qr = []; reg_residual_backslash = []; reg_residual_quadprog=[];
residual_relerr_qr = []; residual_relerr_backslash = []; residual_relerr_quadprog = []; 
times_qr = []; times_backslash = []; times_quadprog=[];

for f = 1:length(files)
    tokens = regexp(files(f).name, 'dataset_N(\d+)_d(\d+)\.mat', 'tokens');
    N = str2double(tokens{1}{1});
    d = str2double(tokens{1}{2});
    dims(end+1) = d;
    Ns(end+1) = N;

    file_path = fullfile(dataset_folder, files(f).name);
    fprintf("\n==> File: %s\n", files(f).name);
    fprintf(logFile, "\n==> File: %s\n", files(f).name);
    load(file_path, 'X', 'Y');

    % Normalizzazione
    [X, mu, sigma] = zscore(X);
    sigma(sigma == 0) = 1;

    inputSize = size(X, 2);
    outputSize = size(Y, 2);

    % ------------------------------- QR ----------------------------------
    optim_qr = QRSolver(lambda);
    net_qr = ELM(inputSize, numUnits, outputSize, actFunc, optim_qr);
    tic;
    net_qr = net_qr.fit(X, Y);
    trainTime_qr = toc;

    predY_qr = net_qr.predict(X);
    res_qr = norm(predY_qr - Y, 'fro');
    rel_err_qr = res_qr / norm(Y, 'fro');

    % Residuo gradiente: ||H^⊤(HW-Y)||
    H_qr = net_qr.input2hidden(X);
    r_grad_qr = norm(H_qr' * (H_qr * net_qr.W2 - Y), 'fro');
    
    % Residuo gradiente del sistema regolarizzato: ||(HᵗH + λI)W - HᵗY|| 
    % -> deve scendere fino alla precisione di macchina
    HtH_qr = H_qr' * H_qr;
    HtY_qr = H_qr' * Y;
    reg_res_qr = norm((HtH_qr + lambda * eye(size(HtH_qr))) * net_qr.W2 - HtY_qr, 'fro');

    fprintf("--- QR ---\n");
    fprintf("Residual: %.4e\n", res_qr);
    fprintf("Relative error: %.4e\n", rel_err_qr);
    fprintf("Gradient residual: %.4e\n", r_grad_qr);
    fprintf("Regularized gradient residual: %.4e\n", reg_res_qr);
    fprintf("Training time: %.4e\n", trainTime_qr);
    fprintf(logFile, "\n--- QR ---\n");
    fprintf(logFile, "Residual: %.4e\n", res_qr);
    fprintf(logFile, "Relative error: %.4e\n", rel_err_qr);
    fprintf(logFile, "Gradient residual: %.4e\n", r_grad_qr);
    fprintf(logFile, "Regularized gradient residual: %.4e\n", reg_res_qr);
    fprintf(logFile, "Training time: %.4e\n", trainTime_qr);

    residual_qr(end+1) = res_qr;
    residual_relerr_qr(end+1) = rel_err_qr;
    residual_grad_qr(end+1) = r_grad_qr;
    reg_residual_qr(end+1)= reg_res_qr;
    times_qr(end+1) = trainTime_qr;

    % -------------- Backslash solving regularized problem ----------------
    H = H_qr; % same hidden layer
    Ahat = [H; sqrt(lambda) * eye(size(H, 2))];
    Yhat = [Y; zeros(size(H, 2), outputSize)];

    tic;
    W2_b = Ahat \ Yhat;
    trainTime_b = toc;

    predY_b = H * W2_b;
    res_b = norm(predY_b - Y, 'fro');
    rel_err_b = res_b / norm(Y, 'fro');
    r_grad_b = norm(H' * (H * W2_b - Y), 'fro');
    HtH = H' * H;
    HtY = H' * Y;
    reg_res_b = norm((HtH + lambda * eye(size(HtH))) * W2_b - HtY, 'fro');


    fprintf("--- Backslash (\\, con regolarizzazione) ---\n");
    fprintf("Residual: %.4e\n", res_b);
    fprintf("Relative error: %.4e\n", rel_err_b);
    fprintf("Gradient residual: %.4e\n", r_grad_b);
    fprintf("Regularized gradient residual: %.4e\n", reg_res_b);
    fprintf("Training time: %.4e\n", trainTime_b);
    fprintf(logFile, "\n--- Backslash (\\, con regolarizzazione) ---\n");
    fprintf(logFile, "Residual: %.4e\n", res_b);
    fprintf(logFile, "Relative error: %.4e\n", rel_err_b);
    fprintf(logFile, "Gradient residual: %.4e\n", r_grad_b);
    fprintf(logFile, "Regularized gradient residual: %.4e\n", reg_res_b);
    fprintf(logFile, "Training time: %.4e\n", trainTime_b);

    residual_backslash(end+1) = res_b;
    residual_relerr_backslash(end+1) = rel_err_b;
    residual_grad_backslash(end+1) = r_grad_b;
    reg_residual_backslash(end+1)= reg_res_b;
    times_backslash(end+1) = trainTime_b;

    % ------------------------------ Quadprog -----------------------------
    W2_qp = zeros(size(H, 2), outputSize);  % Preallocazione
    trainTime_qp = 0;
    Hth = H' * H + lambda * eye(size(H, 2));

    for j = 1:outputSize
        fqp = -H' * Y(:, j);
        opts = optimoptions('quadprog', 'Display', 'off');
        tic;
        w = quadprog(Hth, fqp, [], [], [], [], [], [], [], opts);
        trainTime_qp = trainTime_qp + toc;
        W2_qp(:, j) = w;
    end

    predY_qp = H * W2_qp;
    res_qp = norm(predY_qp - Y, 'fro');
    rel_err_qp = res_qp / norm(Y, 'fro');
    r_grad_qp = norm(H' * (H * W2_qp - Y), 'fro');
    HtH = H' * H;
    HtY = H' * Y;
    reg_res_qp = norm((HtH + lambda * eye(size(HtH))) * W2_qp - HtY, 'fro');

    fprintf("--- Quadprog ---\n");
    fprintf("Residual: %.4e\n", res_qp);
    fprintf("Relative error: %.4e\n", rel_err_qp);
    fprintf("Gradient residual: %.4e\n", r_grad_qp);
    fprintf("Regularized gradient residual: %.4e\n", reg_res_qp);
    fprintf("Training time: %.4e\n", trainTime_qp);
    fprintf(logFile, "\n--- Quadprog ---\n");
    fprintf(logFile, "Residual: %.4e\n", res_qp);
    fprintf(logFile, "Relative error: %.4e\n", rel_err_qp);
    fprintf(logFile, "Gradient residual: %.4e\n", r_grad_qp);
    fprintf(logFile, "Regularized gradient residual: %.4e\n", reg_res_qp);
    fprintf(logFile, "Training time: %.4e\n", trainTime_qp);

    residual_quadprog(end+1) = res_qp;
    residual_relerr_quadprog(end+1) = rel_err_qp;
    residual_grad_quadprog(end+1) = r_grad_qp;
    reg_residual_quadprog(end+1)=reg_res_qp;
    times_quadprog(end+1) = trainTime_qp;

end

save(fullfile('src/M2-A2', 'M2_results.mat'), 'dims', 'Ns', ...
    'residual_qr', 'residual_relerr_qr', 'residual_grad_qr', 'reg_residual_qr', ...
    'times_qr', ...
    'residual_backslash', 'residual_relerr_backslash', ...
    'residual_grad_backslash', 'reg_residual_backslash', 'times_backslash', ...
    'residual_quadprog', 'residual_relerr_quadprog', 'residual_grad_quadprog', ...
    'reg_residual_quadprog', 'times_quadprog');

fprintf("✅ Results saved in src/M2-A2/M2_results.mat\n");
