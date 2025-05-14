clear
fprintf("\n--- M2-A2 plots ---\n");
load('M2_results.mat'); % assumes mse_qr and qp data are in this file

dims = double(dims);
Ns = double(Ns);

unique_Ns = unique(Ns);
unique_ds = unique(dims);

colors = lines(max(length(unique_Ns), length(unique_ds)));

%% 1. MSE vs d (for fixed N)
figure;
hold on;
for i = 1:length(unique_Ns)
    N_val = unique_Ns(i);
    idx = Ns == N_val;
    d_vals = dims(idx);

    % Group by d and average MSE across outputs (x,y,z)
    avg_mse_qr = arrayfun(@(d) mean(mean(mse_qr(Ns == N_val & dims == d, :))), unique_ds);
    avg_mse_qp = arrayfun(@(d) mean(objectives_qp(Ns == N_val & dims == d)) / 3, unique_ds); % assume 3 outputs

    plot(unique_ds, avg_mse_qr, '-o', 'Color', colors(i,:), 'DisplayName', sprintf('QR, N=%d', N_val));
    plot(unique_ds, avg_mse_qp, '--x', 'Color', colors(i,:), 'DisplayName', sprintf('QP, N=%d', N_val));
end
xlabel('Input Dimension (d)');
ylabel('Average MSE');
title('MSE vs Dimension (Fixed N)');
legend('Location', 'northwest');
grid on;
if ~exist('M2-A2/plots', 'dir'); mkdir('M2-A2/plots'); end
saveas(gcf, 'M2-A2/plots/MSE_vs_d_fixedN.png');

%% 2. MSE vs N (for fixed d)
figure;
hold on;
for i = 1:length(unique_ds)
    d_val = unique_ds(i);

    % Group by N and average MSE across outputs
    avg_mse_qr = arrayfun(@(N) mean(mean(mse_qr(Ns == N & dims == d_val, :))), unique_Ns);
    avg_mse_qp = arrayfun(@(N) mean(objectives_qp(Ns == N & dims == d_val)) / 3, unique_Ns); % assume 3 outputs

    plot(unique_Ns, avg_mse_qr, '-o', 'Color', colors(i,:), 'DisplayName', sprintf('QR, d=%d', d_val));
    plot(unique_Ns, avg_mse_qp, '--x', 'Color', colors(i,:), 'DisplayName', sprintf('QP, d=%d', d_val));
end
xlabel('Sample Size (N)');
ylabel('Average MSE');
title('MSE vs Sample Size (Fixed d)');
legend('Location', 'northeast');
grid on;
saveas(gcf, 'M2-A2/plots/MSE_vs_N_fixedD.png');

% 1. Residuals vs d (for fixed N)
figure;
hold on;
for i = 1:length(unique_Ns)
    N_val = unique_Ns(i);
    idx = Ns == N_val;
    d_vals = dims(idx);
    res_qr_vals = residuals_qr(idx);
    res_backslash_vals = residuals_backslash(idx);
    
    % Sort by dimension for plotting
    [sorted_d, sort_idx] = sort(d_vals);
    res_qr_sorted = res_qr_vals(sort_idx);
    res_backslash_sorted = res_backslash_vals(sort_idx);
    
    plot(sorted_d, res_qr_sorted, '-o', 'Color', colors(i,:), 'DisplayName', sprintf('QR, N=%d', N_val));
    plot(sorted_d, res_backslash_sorted, '--x', 'Color', colors(i,:), 'DisplayName', sprintf('Backslash, N=%d', N_val));
end
xlabel('Input Dimension (d)');
ylabel('Residual Norm');
title('Residuals vs Dimension (Fixed N)');
legend('Location', 'northwest');
grid on;
saveas(gcf, 'M2-A2/plots/Residuals_vs_d_fixedN.png');

% 2. Residuals vs N (for fixed d)
figure;
hold on;
for i = 1:length(unique_ds)
    d_val = unique_ds(i);
    idx = dims == d_val;
    N_vals = Ns(idx);
    res_qr_vals = residuals_qr(idx);
    res_backslash_vals = residuals_backslash(idx);
    
    % Sort by N for plotting
    [sorted_N, sort_idx] = sort(N_vals);
    res_qr_sorted = res_qr_vals(sort_idx);
    res_backslash_sorted = res_backslash_vals(sort_idx);
    
    plot(sorted_N, res_qr_sorted, '-o', 'Color', colors(i,:), 'DisplayName', sprintf('QR, d=%d', d_val));
    plot(sorted_N, res_backslash_sorted, '--x', 'Color', colors(i,:), 'DisplayName', sprintf('Backslash, d=%d', d_val));
end
xlabel('Sample Size (N)');
ylabel('Residual Norm');
title('Residuals vs Sample Size (Fixed d)');
legend('Location', 'northeast');
grid on;
saveas(gcf, 'M2-A2/plots/Residuals_vs_N_fixedD.png');