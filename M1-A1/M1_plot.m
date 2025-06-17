clear; clc;

load('M1-A1/M1_results.mat');  % carica: Ns, dims, residual_* e times_*

% Preparazione figure directory
output_dir = 'M1-A1/plots';
if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end

% Unici valori di N e d
unique_Ns = unique(Ns);
unique_ds = unique(dims);

%% === Errore relativo vs d (per ogni N) ===
figure; hold on; grid on;
for i = 1:length(unique_Ns)
    Nval = unique_Ns(i);
    idx = (Ns == Nval);
    plot(dims(idx), residual_relerr_sgd(idx), 'o-', 'LineWidth', 1.5, 'DisplayName', sprintf('SGD, N=%d', Nval));
    plot(dims(idx), residual_relerr_lasso(idx), 's--', 'LineWidth', 1.5, 'DisplayName', sprintf('LASSO, N=%d', Nval));
end
xlabel('d (input dimension)');
ylabel('Relative Error');
legend('Location', 'northwest');
title('Relative Error vs d (fixed N)');
saveas(gcf, fullfile(output_dir, 'relerr_vs_d_fixedN.png'));

%% === Errore relativo vs N (per ogni d) ===
figure; hold on; grid on;
for i = 1:length(unique_ds)
    dval = unique_ds(i);
    idx = (dims == dval);
    plot(Ns(idx), residual_relerr_sgd(idx), 'o-', 'LineWidth', 1.5, 'DisplayName', sprintf('SGD, d=%d', dval));
    plot(Ns(idx), residual_relerr_lasso(idx), 's--', 'LineWidth', 1.5, 'DisplayName', sprintf('LASSO, d=%d', dval));
end
xlabel('N (number of samples)');
ylabel('Relative Error');
legend('Location', 'northeast');
title('Relative Error vs N (fixed d)');
saveas(gcf, fullfile(output_dir, 'relerr_vs_N_fixedd.png'));

%% === Tempo di training vs d (per ogni N) ===
figure; hold on; grid on;
for i = 1:length(unique_Ns)
    Nval = unique_Ns(i);
    idx = (Ns == Nval);
    plot(dims(idx), times_sgd(idx), 'o-', 'LineWidth', 1.5, 'DisplayName', sprintf('SGD, N=%d', Nval));
    plot(dims(idx), times_lasso(idx), 's--', 'LineWidth', 1.5, 'DisplayName', sprintf('LASSO, N=%d', Nval));
end
xlabel('d (input dimension)');
ylabel('Training Time (s)');
legend('Location', 'northwest');
title('Training Time vs d (fixed N)');
saveas(gcf, fullfile(output_dir, 'time_vs_d_fixedN.png'));

%% === Tempo di training vs N (per ogni d) ===
figure; hold on; grid on;
for i = 1:length(unique_ds)
    dval = unique_ds(i);
    idx = (dims == dval);
    plot(Ns(idx), times_sgd(idx), 'o-', 'LineWidth', 1.5, 'DisplayName', sprintf('SGD, d=%d', dval));
    plot(Ns(idx), times_lasso(idx), 's--', 'LineWidth', 1.5, 'DisplayName', sprintf('LASSO, d=%d', dval));
end
xlabel('N (number of samples)');
ylabel('Training Time (s)');
legend('Location', 'northwest');
title('Training Time vs N (fixed d)');
saveas(gcf, fullfile(output_dir, 'time_vs_N_fixedd.png'));
