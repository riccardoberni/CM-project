% Load results
load('M1-A1/M1_results.mat');

% Ensure output folder exists
output_dir = 'M1-A1/plots';
if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end

% Get unique values of N and d
unique_Ns = unique(Ns);
unique_ds = unique(dims);

%% === Relative error vs input dimension d (fixed N) ===
figure; hold on; grid on;
colors = lines(length(unique_Ns));  % Generate distinguishable colors
for i = 1:length(unique_Ns)
    N_val = unique_Ns(i);
    idx = Ns == N_val;

    plot(dims(idx), residual_relerr_sgd(idx), '-o', ...
        'DisplayName', sprintf('SGD, N = %d', N_val), ...
        'Color', colors(i,:));

    plot(dims(idx), residual_relerr_lasso(idx), '--x', ...
        'DisplayName', sprintf('LASSO, N = %d', N_val), ...
        'Color', colors(i,:));
end
xlabel('Input dimension $d$', 'Interpreter', 'latex');
ylabel('Relative error $\| \hat{Y} - Y \| / \| Y \|$', 'Interpreter', 'latex');
title('Relative error vs $d$ (fixed $N$)', 'Interpreter', 'latex');
set(gca, 'YScale', 'log');  % Log scale for better visibility
legend('Location', 'best');
saveas(gcf, fullfile(output_dir, 'M1-relerr_vs_d_fixedN.png'));

%% === Relative error vs sample size N (fixed d) ===
figure; hold on; grid on;
colors = lines(length(unique_ds));
for i = 1:length(unique_ds)
    d_val = unique_ds(i);
    idx = dims == d_val;

    plot(Ns(idx), residual_relerr_sgd(idx), '-o', ...
        'DisplayName', sprintf('SGD, d = %d', d_val), ...
        'Color', colors(i,:));

    plot(Ns(idx), residual_relerr_lasso(idx), '--x', ...
        'DisplayName', sprintf('LASSO, d = %d', d_val), ...
        'Color', colors(i,:));
end
xlabel('Sample size $N$', 'Interpreter', 'latex');
ylabel('Relative error $\| \hat{Y} - Y \| / \| Y \|$', 'Interpreter', 'latex');
title('Relative error vs $N$ (fixed $d$)', 'Interpreter', 'latex');
set(gca, 'YScale', 'log');
legend('Location', 'best');
saveas(gcf, fullfile(output_dir, 'M1-relerr_vs_N_fixedD.png'));
