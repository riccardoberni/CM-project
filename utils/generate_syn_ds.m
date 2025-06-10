% Script per generare e salvare dataset sintetici con output multivariato

% Impostazioni
Ns = [100, 1000, 10000];
ds = [5, 50, 500];
noise = 0.05;
train_ratio = 0.8;
seed = 42;

% Ciclo su tutte le combinazioni
for i = 1:length(Ns)
    for j = 1:length(ds)
        N = Ns(i);
        d = ds(j);

        % ----------------------------
        % Generazione dataset
        rng(seed);  % Per riproducibilità

        X = 2 * rand(N, d) - 1;  % Input uniforme [-1, 1]

        % Output multivariato (x, y, z)
        W_true = randn(d, 3);
        Y_clean = [ ...
            sin(X * W_true(:, 1)), ...
            cos(X * W_true(:, 2)), ...
            tanh(X * W_true(:, 3)) ...
        ];

        Y = Y_clean + noise * randn(N, 3);  % Aggiunta rumore

        
        % ----------------------------
        % Salvataggio nella cartella 'dataset'
        output_folder = 'datasets/syntethic-datasets';
        filename = sprintf('%s/dataset_N%d_d%d.mat', output_folder, N, d);
        save(filename, 'X', 'Y');

        % Output console
        fprintf('Creato dataset: N=%d, d=%d --> salvato in %s\n', N, d, filename);
    end
end