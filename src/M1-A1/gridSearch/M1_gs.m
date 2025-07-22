function M1_gs(lambda)
  fprintf("\n--- M1-A1 Grid Search on synthetic datasets ---");
  % Dataset 
  %dataset_folder = 'datasets/syntethic-datasets';
  dataset_folder = 'datasets/easy-datasets';
  files = dir(fullfile(dataset_folder, 'dataset_N*_d*.mat'));

  % Hyper-parameters values
  betas = [0.3, 0.5, 0.7, 0.9];
  lrs = [5e-2, 1e-3, 1e-2, 1e-1];

  bestParams = struct();
  bestScore = Inf;

  for beta = betas
    for lr = lrs
      fprintf("\nlr: %.1e", lr);
      fprintf("\nbeta: %.2f", beta);
      % Results inizialization
      dims = []; Ns = [];
      residual_sgd = []; 
      residual_relerr_sgd = []; 
      times_sgd = [];
      % Results table
      results = table('Size', [0, 7], ...
               'VariableTypes', {'double', 'double', 'string', 'double', 'double', 'double', 'double'}, ...
               'VariableNames', {'N', 'd', 'Method','Residual','RelError', 'W2Norm', 'Time'});
      optim_sgd = SGD(lambda, beta, lr, 200000);
      for f = 1:length(files)
        tokens = regexp(files(f).name, 'dataset_N(\d+)_d(\d+)\.mat', 'tokens');
        N = str2double(tokens{1}{1});
        d = str2double(tokens{1}{2});
        dims(end+1) = d;
        Ns(end+1) = N;
        
        % Dataset loader
        file_path = fullfile(dataset_folder, files(f).name);
        fprintf("\n==> File: %s", files(f).name);
        load(file_path, 'X', 'Y');
    
        % Normalization
        [X, muX, sigmaX] = zscore(X);
        sigmaX(sigmaX == 0) = 1;
        [Y, muY, sigmaY] = zscore(Y);
        sigmaY(sigmaY == 0) = 1;
    
        inputSize = size(X, 2);
        outputSize = size(Y, 2);
    
        % ---------------------------- SGD ----------------------------
        net_sgd = ELM(inputSize, 100, outputSize, actfunctions.tanh, optim_sgd);
        tic;
        net_sgd = net_sgd.fit(X, Y);
        trainTime_sgd = toc;
     
        predY_sgd = net_sgd.predict(X);
        residual_s = norm(predY_sgd - Y, 'fro');
        rel_error_s = residual_s / norm(Y, 'fro');
    
        residual_sgd(end+1) = residual_s;
        residual_relerr_sgd(end+1) = rel_error_s;
        times_sgd(end+1) = trainTime_sgd;
        results = [results; {N, d, 'SGD', residual_s, rel_error_s, norm(net_sgd.W2, 'fro'), trainTime_sgd}];
   
      end
      fprintf("\n--- RESULTS ---\n");
      disp(results);
      meanRelErr = mean(residual_relerr_sgd);
      % Aggiorna bestScore solo se la media è migliore
      if meanRelErr < bestScore
          bestScore = meanRelErr;
          bestParams.lr = lr;
          bestParams.beta = beta;
      end
    end
  end
  save('src/M1-A1/gridSearch/M1_bestParams.mat', 'bestParams');
  fprintf("Best params:\n");
  disp(bestParams);  
  fprintf("Best rel_error: %.2e\n", bestScore);
end