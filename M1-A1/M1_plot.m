clear
load('M1_results.mat'); % assumes mse_sgd and mse_lasso are [n_runs x 3] arrays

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
    avg_mse_sgd = arrayfun(@(d) mean(mean(mse_sgd(Ns == N_val & dims == d, :))), unique_ds);
    avg_mse_lasso = arrayfun(@(d) mean(mean(mse_lasso(Ns == N_val & dims == d, :))), unique_ds);
    
    plot(unique_ds, avg_mse_sgd, '-o', 'Color', colors(i,:), 'DisplayName', sprintf('SGD, N=%d', N_val));
    plot(unique_ds, avg_mse_lasso, '--x', 'Color', colors(i,:), 'DisplayName', sprintf('LASSO, N=%d', N_val));
end
xlabel('Input Dimension (d)');
ylabel('Average MSE');
title('MSE vs Dimension (Fixed N)');
legend('Location', 'northwest');
grid on;
saveas(gcf, 'M1-A1/plots/MSE_vs_d_fixedN.png');

%% 2. MSE vs N (for fixed d)
figure;
hold on;
for i = 1:length(unique_ds)
    d_val = unique_ds(i);
    
    % Group by N and average MSE across outputs
    avg_mse_sgd = arrayfun(@(N) mean(mean(mse_sgd(Ns == N & dims == d_val, :))), unique_Ns);
    avg_mse_lasso = arrayfun(@(N) mean(mean(mse_lasso(Ns == N & dims == d_val, :))), unique_Ns);
    
    plot(unique_Ns, avg_mse_sgd, '-o', 'Color', colors(i,:), 'DisplayName', sprintf('SGD, d=%d', d_val));
    plot(unique_Ns, avg_mse_lasso, '--x', 'Color', colors(i,:), 'DisplayName', sprintf('LASSO, d=%d', d_val));
end
xlabel('Sample Size (N)');
ylabel('Average MSE');
title('MSE vs Sample Size (Fixed d)');
legend('Location', 'northeast');
grid on;
saveas(gcf, 'M1-A1/plots/MSE_vs_N_fixedD.png');


% figure;
% hold on;
% for i = 1:length(unique_Ns)
%     N_val = unique_Ns(i);
%     idx = Ns == N_val;
%     d_vals = dims(idx);
% 
%     plot(d_vals, times_sgd(idx), '-o', 'Color', colors(i,:), 'DisplayName', sprintf('SGD, N=%d', N_val));
%     plot(d_vals, times_lasso(idx), '--x', 'Color', colors(i,:), 'DisplayName', sprintf('LASSO, N=%d', N_val));
% end
% xlabel('Input Dimension (d)');
% ylabel('Training Time [s]');
% legend('Location', 'northwest');
% title('Training Time vs Input Dimension for Different N');
% grid on;

% figure;
% hold on;
% for i = 1:length(unique_Ns)
%     N_val = unique_Ns(i);
%     idx = Ns == N_val;
%     d_vals = dims(idx);
%     mse_diff = mean(mse_sgd(idx, :) - mse_lasso(idx, :), 2);
% 
%     plot(d_vals, mse_diff, '-s', 'Color', colors(i,:), 'DisplayName', sprintf('N=%d', N_val));
% end
% yline(0, '--k');
% xlabel('Input Dimension (d)');
% ylabel('MSE Difference (SGD - LASSO)');
% legend('Location', 'best');
% title('Difference in Average MSE (SGD - LASSO)');
% grid on;
