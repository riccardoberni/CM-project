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
      [m, n] = size(A);
      c = size(Y, 2);
      W2 = randn(n, c) * 0.1;
  
      eta_0 = obj.lr;
      max_iter = 20000;
      tol = 1e-3;
      d_prev = zeros(n, c);
      err_trace = zeros(max_iter, 1);
      tic;
      for iter = 1:max_iter
          E = A * W2 - Y;
          res = norm(E, 'fro');
          rel_err = res / norm(Y, 'fro');
          err_trace(iter) = rel_err; % tiene traccia dell'errore
          if rel_err < tol
              break;
          end
  
          grad = 2 * A' * E + obj.lambda * sign(W2); 
          alpha_i = 1 / (1 + obj.beta * iter);
          d = alpha_i * (-grad) + (1 - alpha_i) * d_prev;
          d = d / norm(d, 'fro');  % direzione a norma unitaria
  
          eta = eta_0 / sqrt(iter);
          W2 = W2 + eta * d;
          d_prev = d;
          
      end
      elapsed = toc;
      stats.iterations = iter;
      stats.residual_norm = res;
      stats.relative_error = rel_err;
      stats.time = elapsed;
      stats.converged = (rel_err < tol);
      stats.error_trace = err_trace(1:iter);
    end
  end
end
