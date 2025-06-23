clear; clc;

% Load results: Ns, dims, residual_*, times_*
load('M2-A2/M2_results.mat');

% Prepare output directory for plots
output_dir = 'M2-A2/plots';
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
    plot(dims(idx), residual_relerr_backslash(idx), 's--', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('Backslash, N=%d', Nval));
end
xlabel('d (input dimension)');
ylabel('Relative Error');
legend('Location', 'northwest');
title('Relative Error vs d (fixed N)');
saveas(gcf, fullfile(output_dir, 'M2-relerr_vs_d_fixedN.png'));

%% === Relative Error vs N (for each fixed d) ===
figure; hold on; grid on;
for i = 1:length(unique_ds)
    dval = unique_ds(i);
    idx = (dims == dval);
    plot(Ns(idx), residual_relerr_qr(idx), 'o-', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('QR, d=%d', dval));
    plot(Ns(idx), residual_relerr_backslash(idx), 's--', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('Backslash, d=%d', dval));
end
xlabel('N (number of samples)');
ylabel('Relative Error');
legend('Location', 'northeast');
title('Relative Error vs N (fixed d)');
saveas(gcf, fullfile(output_dir, 'M2-relerr_vs_N_fixedd.png'));

%% === Training Time vs d (for each fixed N) ===
figure; hold on; grid on;
for i = 1:length(unique_Ns)
    Nval = unique_Ns(i);
    idx = (Ns == Nval);
    plot(dims(idx), times_qr(idx), 'o-', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('QR, N=%d', Nval));
    plot(dims(idx), times_backslash(idx), 's--', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('Backslash, N=%d', Nval));
end
xlabel('d (input dimension)');
ylabel('Training Time (s)');
set(gca, 'YScale', 'log');
legend('Location', 'northwest');
title('Training Time vs d (fixed N)');
saveas(gcf, fullfile(output_dir, 'M2-time_vs_d_fixedN.png'));

%% === Training Time vs N (for each fixed d) ===
figure; hold on; grid on;
for i = 1:length(unique_ds)
    dval = unique_ds(i);
    idx = (dims == dval);
    plot(Ns(idx), times_qr(idx), 'o-', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('QR, d=%d', dval));
    plot(Ns(idx), times_backslash(idx), 's--', 'LineWidth', 1.5, ...
        'DisplayName', sprintf('Backslash, d=%d', dval));
end
xlabel('N (number of samples)');
ylabel('Training Time (s)');
set(gca, 'YScale', 'log');
legend('Location', 'northwest');
title('Training Time vs N (fixed d)');
saveas(gcf, fullfile(output_dir, 'M2-time_vs_N_fixedd.png'));
