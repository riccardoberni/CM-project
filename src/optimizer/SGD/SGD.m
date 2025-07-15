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
      [~, n] = size(A);
      c = size(Y, 2);
      W2 = zeros(n, c);  

      max_iter = 2e5;
      tol = 1e-3;
      D_prev = zeros(n, c);
     
      err_trace = zeros(max_iter, 1);

      tic;
      for iter = 1:max_iter

          % residual
          E = A * W2 - Y; 

          % subgradient
          G = 2 * (A' * E) + obj.lambda * sign(W2);
          
          % Deflected direction
          D = obj.beta * G + (1 - obj.beta) * D_prev;

          % Step size (learning rate scaling)
          step = obj.lr/ (norm(D, 'fro')^2 + 1e-8);
          
          % Update weights
          W2 = W2 - step * D;

          res = norm(E, 'fro');
          rel_err = res / norm(Y, 'fro');
          err_trace(iter) = rel_err; % keep track of the error
          
          % Criterio di arresto: subgradiente piccolo
          if rel_err < tol || norm(D, 'fro') < 1e-4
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
      figure;
      semilogy(err_trace(1:iter));
      xlabel('Iterazione');
      ylabel('Errore relativo (log)');
      title('Convergenza del metodo subgradiente');
      grid on;
    end
  end
end