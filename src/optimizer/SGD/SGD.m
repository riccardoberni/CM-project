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
      W2 = zeros(n, c);  
      
      eta_0 = obj.lr;
      max_iter = 1e5;
      tol = 1e-3;
      D_prev = zeros(n, c);
     
      err_trace = zeros(max_iter, 1);

      tic;
      for iter = 1:max_iter

          % residual
          E = A * W2 - Y; 

          % subgradient
          G = A' * E + obj.lambda;  
          
          % Deflected direction
          D = obj.beta * G + (1 - obj.beta) * D_prev;

          % Step size (learning rate scaling)
          step = obj.lr / (norm(D, 'fro')^2 + 1e-8);
          
          % Update weights
          W2 = W2 - step * D;

          res = norm(E, 'fro');
          rel_err = res / norm(Y, 'fro');
          err_trace(iter) = rel_err; % keep track of the error
          
          % Criterio di arresto: subgradiente piccolo
          if norm(G, 'fro') < tol
              break;
          end
                   
          % Update memory
          D_prev = D;       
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