classdef metrics

  methods (Static)

    function dict = mse()
      dict = struct('name', 'mse', ...
                    'func', @(X, Y) mean((X-Y).^2));
    end

  end

end