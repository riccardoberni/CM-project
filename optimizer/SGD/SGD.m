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
    function W2 = optimize(obj, A, Y)
      n = size(A,2);
      c = size(Y, 2);
      W2 = randn(n, c) * obj.lr; 
      
      eta_0 = 1e-6; % Passo iniziale
      max_iter = 20000;
             
      d_prev = zeros(n, c); % Direzione del sottogradiente precedente

      for iter = 1:max_iter
          eta = eta_0 / (1 + obj.lambda * iter); % Passo decrescente
          E = A * W2 - Y; % Errore              
          grad = A' * E + obj.lambda * sign(W2); % L1 regularization
          
          d = -grad + obj.beta * d_prev; % Direzione deflessa
          W2 = W2 + eta * d;
          d_prev = d;
      end
    end
  end
end
