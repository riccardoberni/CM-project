classdef LassoSolver < Optimizer

  properties (Constant)
      name = "LASSO"
  end

  properties
    lambda
  end

  methods

    function obj = LassoSolver(lambda)
      obj.lambda = lambda;
    end

    function [W2, stats] = optimize(obj, H, Y)
      % H: hidden layer matrix (m × n)
      % Y: target output (m × c)
      [~, c] = size(Y);
      n = size(H, 2);
      W2 = zeros(n, c);
      Intercept = zeros(1, c);
      tic;
      for i = 1:c
        [B_tmp, FitInfo] = lasso(H, Y(:, i), 'Lambda', obj.lambda);
        W2(:, i) = B_tmp;
        Intercept(i) = FitInfo.Intercept;
      end
      elapsed = toc;

      % Calcolo predizione per il residuo
      Y_pred = H * W2 + Intercept;
      residual = norm(Y_pred - Y, 'fro');
      rel_err = residual / norm(Y, 'fro');

      % Statistiche compatibili
      stats.iterations = 1;  % metodo diretto
      stats.residual_norm = residual;
      stats.relative_error = rel_err;
      stats.time = elapsed;
      stats.intercept = Intercept;  % opzionale
    end

  end

end
