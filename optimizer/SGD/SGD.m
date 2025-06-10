classdef SGD < Optimizer
  properties (Constant)
      name = "Deflected Subgradient Method"
  end
  properties
    lambda
    beta
    lr
  end
  methods
    function obj = SGD(lambda, beta, lr)
      obj.lambda = lambda;
      obj.beta = beta;
      obj.lr = lr;
    end
    function [W2, stats] = optimize(obj, A, Y)
        n = size(A,2);
        c = size(Y, 2);
        W2 = randn(n, c) * obj.lr;
    
        eta_0 = obj.lr; % Imposta il passo iniziale come parametro
        max_iter = 20000;
        tol = 1e-3;  % Soglia per errore relativo
    
        d_prev = zeros(n, c);
    
        tic;
        for iter = 1:max_iter
            eta = eta_0 / (1 + obj.lambda * iter);
            E = A * W2 - Y;
            res = norm(E, 'fro');
            rel_err = res / norm(Y, 'fro');
    
            % Criterio di arresto
            if rel_err < tol
                break;
            end
    
            grad = A' * E + obj.lambda * sign(W2);
            d = -grad + obj.beta * d_prev;
            W2 = W2 + eta * d;
            d_prev = d;
        end
        elapsed = toc;
    
        stats.iterations = iter;
        stats.residual_norm = res;
        stats.relative_error = rel_err;
        stats.time = elapsed;
        stats.converged = (rel_err < tol);
    end
  end
end
