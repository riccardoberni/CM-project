function X = qr_solve_regularized(A, Y, lambda)
  % Solve (AᵗA + λI)X = AᵗY using QR on [A; sqrt(λ)*I] without building Q

  [m, n] = size(A);
  Ahat = [A; sqrt(lambda) * eye(n)];
  Yhat = [Y; zeros(n, size(Y, 2))];

  % Factorization reduced QR of Ahat
  R = Ahat;
  for k = 1:n
      [u, ~] = householder_vector(R(k:end, k));
      R(k:end, k:end) = R(k:end, k:end) - 2 * u * (u' * R(k:end, k:end));
      Yhat(k:end, :) = Yhat(k:end, :) - 2 * u * (u' * Yhat(k:end, :));
  end
  
  % Triangular system
  R = R(1:n, :); 
  Ytilde = Yhat(1:n, :);
  X = R \ Ytilde;
end
