function create_easy_datasets()
    rng(42);  % per riproducibilità
    Ns = [100, 1000, 10000];
    ds = [5, 50, 500];

    for N = Ns
        for d = ds
            % Genera input con distribuzione normale standard
            X = randn(N, d);

            % Crea un vettore di pesi W con elementi piccoli
            trueW = randn(d, 1) * 0.5;

            % Calcola Y con una relazione lineare + rumore piccolo
            Y = X * trueW + 0.01 * randn(N, 1);

            % Salva
            fname = sprintf('datasets/easy-datasets/dataset_N%d_d%d.mat', N, d);
            if ~isfolder('datasets/easy-datasets')
                mkdir('datasets/easy-datasets');
            end
            save(fname, 'X', 'Y');
            fprintf("✅ Saved %s\n", fname);
        end
    end
end