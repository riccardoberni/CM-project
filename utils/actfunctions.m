classdef actfunctions

  methods (Static)

    function dict = sigmoid()
      sig = @(x) 1./(1+exp(-x));
      dict = struct('name', 'sigmoid', ...
                    'func', sig, ...
                    'deriv', @(x) sig(x).*(1-sig(x)));
    end

    function dict = relu()
      dict = struct('name', 'relu', ...
                    'func', @(x) max(x, 0), ...
                    'deriv', @deriv);
      
      function res = deriv(X)
        res = zeros(size(X));
        res(X>0) = 1;
      end
      
    end

    function dict = tanh()
      dict = struct('name', 'tanh', ...
                    'func', @(x) tanh(x), ...
                    'deriv', @(x) 1 - tanh(x).^2);
    end

  end

end
