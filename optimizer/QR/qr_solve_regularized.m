function X = qr_solve_regularized(A, Y, lambda)
  % Risolve (AᵗA + λI)X = AᵗY usando QR su [A; sqrt(λ)*I] senza costruire Q

  [m, n] = size(A);
  Ahat = [A; sqrt(lambda) * eye(n)];
  Yhat = [Y; zeros(n, size(Y, 2))];

  % Fattorizzazione QR ridotta di Ahat
  R = Ahat;
  for k = 1:n
      [u, ~] = householder_vector(R(k:end, k));
      R(k:end, k:end) = R(k:end, k:end) - 2 * u * (u' * R(k:end, k:end));
      Yhat(k:end, :) = Yhat(k:end, :) - 2 * u * (u' * Yhat(k:end, :));
  end

  R = R(1:n, :);  % triangolare superiore
  Ytilde = Yhat(1:n, :);

  % Risolvi sistema triangolare R * X = Ytilde
  X = R \ Ytilde;
end
