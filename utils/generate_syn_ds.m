% Script to generate and save synthetic dataset with multivariate output 

Ns = [100, 1000, 10000];
ds = [5, 50, 500];
noise = 0.05;
train_ratio = 0.8;
seed = 42;

% output folder
output_folder = 'datasets/syntethic-datasets';
if ~exist(output_folder, 'dir')
    mkdir(output_folder);
end

% For all combinations
for i = 1:length(Ns)
    for j = 1:length(ds)
        N = Ns(i);
        d = ds(j);

        % ----------------------------
        % Dataset generation
        rng(seed);  
        X = 2 * rand(N, d) - 1;  
        X = (X - mean(X)) ./ std(X);

        % Multivariate output  (x, y, z)
        W_true = randn(d, 3);
        Y_clean = [ ...
            sin(X * W_true(:, 1)), ...
            cos(X * W_true(:, 2)), ...
            tanh(X * W_true(:, 3)) ...
        ];   
        
        % Add noise
        Y = Y_clean + noise * randn(N, 3); 

        % ----------------------------
        % Save in 'dataset'
        filename = sprintf('%s/dataset_N%d_d%d.mat', output_folder, N, d);
        save(filename, 'X', 'Y');

        % Output console
        fprintf('Creato dataset: N=%d, d=%d --> salvato in %s\n', N, d, filename);
    end
end