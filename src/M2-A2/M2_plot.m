clear

% Load results: Ns, dims, residual_*, times_*
load('src/M2-A2/M2_results.mat');

% Prepare output directory for plots
output_dir = 'src/M2-A2/plots';
if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end

% Unique values of N and d
unique_Ns = unique(Ns);
unique_ds = unique(dims);

%% === Relative Error vs d (for each fixed N) ===
figure; hold on; grid on;
for i = 1:length(unique_Ns)
    Nval = unique_Ns(i);
    idx = (Ns == Nval);
    plot(dims(idx), residual_relerr_qr(idx), 'o-', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('QR, N=%d', Nval));
    plot(dims(idx), residual_relerr_quadprog(idx), 's--', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('QuadProg, N=%d', Nval));
    plot(dims(idx), residual_relerr_backslash(idx), 's--', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('Backslash, N=%d', Nval));
end
xlabel('d (input dimension)');
ylabel('Relative Error');
legend('Location', 'eastoutside');
set(gcf, 'Position', [100, 100, 900, 500]); 
set(gca, 'Position', [0.1, 0.15, 0.65, 0.75]); 
title('Relative Error vs d (fixed N)');
saveas(gcf, fullfile(output_dir, 'M2-relerr_vs_d_fixedN.png'));

%% === Relative Error vs N (for each fixed d) ===
figure; hold on; grid on;
for i = 1:length(unique_ds)
    dval = unique_ds(i);
    idx = (dims == dval);
    plot(Ns(idx), residual_relerr_qr(idx), 'o-', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('QR, d=%d', dval));
    plot(Ns(idx), residual_relerr_quadprog(idx), 'o-', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('QuadProg, d=%d', dval));
    plot(Ns(idx), residual_relerr_backslash(idx), 's--', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('Backslash, d=%d', dval));
end
xlabel('N (number of samples)');
ylabel('Relative Error');
legend('Location', 'eastoutside');
set(gcf, 'Position', [100, 100, 900, 500]); 
set(gca, 'Position', [0.1, 0.15, 0.65, 0.75]); 
title('Relative Error vs N (fixed d)');
saveas(gcf, fullfile(output_dir, 'M2-relerr_vs_N_fixedd.png'));

%% === Training Time vs d (for each fixed N) ===
figure; hold on; grid on;
for i = 1:length(unique_Ns)
    Nval = unique_Ns(i);
    idx = (Ns == Nval);
    plot(dims(idx), times_qr(idx), 'o-', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('QR, N=%d', Nval));
    plot(dims(idx), times_quadprog(idx), 'o-', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('QuadProg, N=%d', Nval));
    plot(dims(idx), times_backslash(idx), 's--', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('Backslash, N=%d', Nval));
end
xlabel('d (input dimension)');
ylabel('Training Time (s)');
set(gca, 'YScale', 'log');
legend('Location', 'eastoutside');
set(gcf, 'Position', [100, 100, 900, 500]); 
set(gca, 'Position', [0.1, 0.15, 0.65, 0.75]); 
title('Training Time vs d (fixed N)');
saveas(gcf, fullfile(output_dir, 'M2-time_vs_d_fixedN.png'));

%% === Training Time vs N (for each fixed d) ===
figure; hold on; grid on;
for i = 1:length(unique_ds)
    dval = unique_ds(i);
    idx = (dims == dval);
    plot(Ns(idx), times_qr(idx), 'o-', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('QR, d=%d', dval));
    plot(Ns(idx), times_quadprog(idx), 'o-', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('QuadProg, d=%d', dval));
    plot(Ns(idx), times_backslash(idx), 's--', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('Backslash, d=%d', dval));
end
xlabel('N (number of samples)');
ylabel('Training Time (s)');
set(gca, 'YScale', 'log');
legend('Location', 'eastoutside');
set(gcf, 'Position', [100, 100, 900, 500]); 
set(gca, 'Position', [0.1, 0.15, 0.65, 0.75]); 
title('Training Time vs N (fixed d)');
saveas(gcf, fullfile(output_dir, 'M2-time_vs_N_fixedd.png'));

%% === Gradient Residual vs d (for each fixed N) ===
figure; hold on; grid on;
for i = 1:length(unique_Ns)
    Nval = unique_Ns(i);
    idx = (Ns == Nval);
    plot(dims(idx), residual_grad_qr(idx), 'o-', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('QR, N=%d', Nval));
    plot(dims(idx), residual_grad_quadprog(idx), 's--', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('QuadProg, N=%d', Nval));
    plot(dims(idx), residual_grad_backslash(idx), 's--', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('Backslash, N=%d', Nval));
end
xlabel('d (input dimension)');
ylabel('Gradient Residual');
legend('Location', 'eastoutside');
set(gcf, 'Position', [100, 100, 900, 500]); 
set(gca, 'Position', [0.1, 0.15, 0.65, 0.75]); 
title('Gradient Residual vs d (fixed N)');
set(gca, 'YScale', 'log');
saveas(gcf, fullfile(output_dir, 'M2-resgrad_vs_d_fixedN.png'));

%% === Gradient Residual vs N (for each fixed d) ===
figure; hold on; grid on;
for i = 1:length(unique_ds)
    dval = unique_ds(i);
    idx = (dims == dval);
    plot(Ns(idx), residual_grad_qr(idx), 'o-', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('QR, d=%d', dval));
    plot(Ns(idx), residual_grad_quadprog(idx), 'o-', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('QuadProg, d=%d', dval));
    plot(Ns(idx), residual_grad_backslash(idx), 's--', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('Backslash, d=%d', dval));
end
xlabel('N (number of samples)');
ylabel('Gradient Residual');
legend('Location', 'eastoutside');
set(gcf, 'Position', [100, 100, 900, 500]); 
set(gca, 'Position', [0.1, 0.15, 0.65, 0.75]); 
title('Gradient Residual vs N (fixed d)');
set(gca, 'YScale', 'log');
saveas(gcf, fullfile(output_dir, 'M2-resgrad_vs_N_fixedd.png'));

%% === Regularized Gradient Residual vs d (for each fixed N) ===
figure; hold on; grid on;
for i = 1:length(unique_Ns)
    Nval = unique_Ns(i);
    idx = (Ns == Nval);
    plot(dims(idx), reg_residual_qr(idx), 'o-', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('QR, N=%d', Nval));
    plot(dims(idx), reg_residual_quadprog(idx), 's--', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('QuadProg, N=%d', Nval));
    plot(dims(idx), reg_residual_backslash(idx), 's--', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('Backslash, N=%d', Nval));
end
xlabel('d (input dimension)');
ylabel('Regularized Gradient Residual');
legend('Location', 'eastoutside');
set(gcf, 'Position', [100, 100, 900, 500]); 
set(gca, 'Position', [0.1, 0.15, 0.65, 0.75]); 
title('Regularized Gradient Residual vs d (fixed N)');
set(gca, 'YScale', 'log');
saveas(gcf, fullfile(output_dir, 'M2-regresgrad_vs_d_fixedN.png'));

%% === Regularized Gradient Residual vs N (for each fixed d) ===
figure; hold on; grid on;
for i = 1:length(unique_ds)
    dval = unique_ds(i);
    idx = (dims == dval);
    plot(Ns(idx), reg_residual_qr(idx), 'o-', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('QR, d=%d', dval));
    plot(Ns(idx), reg_residual_quadprog(idx), 's--', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('QuadProg, d=%d', dval));
    plot(Ns(idx), reg_residual_backslash(idx), 's--', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('Backslash, d=%d', dval));
end
xlabel('N (number of samples)');
ylabel('Regularized Gradient Residual');
legend('Location', 'eastoutside');
set(gcf, 'Position', [100, 100, 900, 500]); 
set(gca, 'Position', [0.1, 0.15, 0.65, 0.75]); 
title('Regularized Gradient Residual vs N (fixed d)');
set(gca, 'YScale', 'log');
saveas(gcf, fullfile(output_dir, 'M2-regresgrad_vs_N_fixedd.png'));
