classdef ELM

  properties
    actFunc
    optim
  end

  properties (Access=private)
    W1
    W2
  end

  methods

    function obj = ELM(inputSize, ...
        numUnits, outputSize, actFunc, optim)
      %{
        Class implementation of an extreme learning machine (ELM)

        Public properties:
          actFunc: activation function
          optim: type of solver for the linear laest-square problem

        Private properties:
          W1: hidden random layer (of dim inputSize x numUnits)
          W2: output layer (of dim numUnits x outputSize)
      %}
      
      obj.W1 = rand(inputSize, numUnits);
      obj.W2 = zeros(numUnits, outputSize);
      obj.actFunc = actFunc;
      obj.optim = optim;
    end

    function [obj, stats] = fit(obj, X, Y)
        H = obj.input2hidden(X);
        
        % Timing e ottimizzazione
        tic;
        [W2_opt, stats] = obj.optim.optimize(H, Y);  % assume che il solver restituisca stats
        elapsed = toc;
    
        obj.W2 = W2_opt;
    
        % Aggiunta del tempo nel caso non ci fosse
        if ~isfield(stats, 'time')
            stats.time = elapsed;
        end
    end


    function Y = predict(obj, X)
      H = obj.input2hidden(X);
      Y = H*obj.W2;
    end

  end

  methods (Access=private)

    function H = input2hidden(obj, X)
      H = obj.actFunc.func(X*obj.W1);
    end

  end

end