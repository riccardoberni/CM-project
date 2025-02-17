classdef QRSolver < Optimizer

  properties (Constant)
    name = "QR"
  end

  properties
    lambda
  end

  methods

    function obj = QRSolver(lambda)
      obj.lambda = lambda;
    end

    function X = optimize(obj, Y, A)
      [~, n] = size(A);
      Yhat = [Y; zeros(n, 1)];
      Ahat = [A; sqrt(obj.lambda)*eye(n)];
      [Q, R] = qr_factorization(Ahat);
      X = R\(Q'*Yhat);
    end

  end

end