**Project 21**
(M1) is a so-called extreme learning, i.e., a neural network with one hidden layer, 
, where the weight matrix for the hidden layer 
 is a fixed random matrix, 
 is an elementwise activation function of your choice, and the output weight matrix 
 is chosen by solving a linear least-squares problem, with 
 regularization.

(M2) as (M1) but with 
 regularization.

(A1) is an algorithm of the class of deflected subgradient methods, cf. also here.

(A2) is a direct linear least-squares solver of your choice (Cholesky, QR, or SVD), applied to (M2).

No off-the-shelf solvers allowed.
