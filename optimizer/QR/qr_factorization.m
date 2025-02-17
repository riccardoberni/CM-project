function [Q, R] = qr_factorization(A)
  [m, n] = size(A);
  Q = eye(m);
  it = min(m-1, n);
  for k=1:it
    [u, s] = householder_vector(A(k:end, k));
    A(k, k) = s;
    A(k+1:end, k) = 0;
    A(k:end, k+1:end) = A(k:end, k+1:end)-2*u*(u'*A(k:end, k+1:end));
    Q(:, k:end) = Q(:, k:end)-2*(Q(:, k:end)*u)*u';
  end
  Q = Q(:, 1:n);
  R = A(1:n, 1:n);
end