classdef QRSolver < Optimizer

  properties (Constant)
    name = "QR"
  end

  properties
    lambda
  end

  methods

    function obj = QRSolver(lambda)
      obj.lambda = lambda;
    end

    function [X, stats] = optimize(obj, A, Y)
        [~, n] = size(A);
        Yhat = [Y; zeros(n, size(Y, 2))];
        Ahat = [A; sqrt(obj.lambda)*eye(n)];
    
        tic;
        [Q, R] = qr_factorization(Ahat);
        X = R \ (Q' * Yhat);
        elapsed = toc;
    
        residual = norm(A * X - Y, 'fro');
    
        stats.iterations = 1;  % metodo diretto → 1 "iterazione"
        stats.residual_norm = residual;
        stats.time = elapsed;
    end

  end

end