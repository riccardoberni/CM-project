function [u, s] = householder_vector(x)
  %{
    Function seen during class to compute Householder vectors
  
    Input:
      x: input array
  
    Output:
      u: householder vector
      s: norm of the input array
  %}

  s = norm(x);
  if x(1) >=0, s=-s; end
  v = x;
  v(1) = v(1) - s;
  u = v/norm(v);
end