load('M1_results.mat');

% Unique sorted N and d
N_vals = unique(Ns);
d_vals = unique(dims);
numN = length(N_vals);
numD = length(d_vals);

% Initialize matrices for heatmaps
heat_sgd = NaN(numN, numD);
heat_lasso = NaN(numN, numD);

% Fill matrices with average MSE
for i = 1:length(Ns)
    n_idx = find(N_vals == Ns(i));
    d_idx = find(d_vals == dims(i));
    
    heat_sgd(n_idx, d_idx) = mean(mse_sgd(i, :));
    heat_lasso(n_idx, d_idx) = mean(mse_lasso(i, :));
end

figure;
imagesc(d_vals, N_vals, heat_sgd);
colorbar;
xlabel('Input Dimension (d)');
ylabel('Number of Samples (N)');
title('SGD - Average MSE');
set(gca, 'YDir', 'normal'); % Keep origin top-left

figure;
imagesc(d_vals, N_vals, heat_lasso);
colorbar;
xlabel('Input Dimension (d)');
ylabel('Number of Samples (N)');
title('LASSO - Average MSE');
set(gca, 'YDir', 'normal');

figure;
imagesc(d_vals, N_vals, heat_sgd - heat_lasso);
colorbar;
xlabel('Input Dimension (d)');
ylabel('Number of Samples (N)');
title('MSE Difference (SGD - LASSO)');
set(gca, 'YDir', 'normal');
