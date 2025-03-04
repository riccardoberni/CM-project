classdef SGD < Optimizer
  properties (Constant)
      name = "Deflected Subgradient Method"
  end

  methods
    function W2 = optimize(obj, A, Y)
      [~, n] = size(A);
      c = size(Y, 2);
      W2 = randn(n, c) * 0.01; 
      
      lambda = 1e-4;
      eta_0 = 1e-6; % Passo iniziale
      max_iter = 10000;
      beta = 0.9;       
      d_prev = zeros(n, c); % Direzione del sottogradiente precedente

      for iter = 1:max_iter
          eta = eta_0 / (1 + lambda * iter); % Passo decrescente
          E = A * W2 - Y; % Errore              
          grad = A' * E + lambda * sign(W2); 
          
          d = -grad + beta * d_prev; % Direzione deflessa
          W2 = W2 + eta * d;
          d_prev = d;
      end
    end
  end
end
