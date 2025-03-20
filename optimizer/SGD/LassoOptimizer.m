classdef LassoOptimizer < Optimizer
  properties (Constant)
      name = "Lasso"
  end
  properties
    lambda
  end
  methods
    function obj = LassoOptimizer(lambda)
      obj.lambda = lambda;
    end
    function W2 = optimize(obj, A, Y)
      n = size(A,2);
      c = size(Y, 2);
      W2 = zeros(n, c);      
           
      for i = 1:c
          W2(:, i) = lasso(A, Y(:, i), 'Lambda', obj.lambda);
      end
    end
  end
end