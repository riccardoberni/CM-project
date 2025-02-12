## Project 21

(M1) is a so-called *extreme learning*, i.e., a neural network with one hidden layer,

    y = W₂ σ(W₁ x),

where the weight matrix for the hidden layer `W₁` is a fixed random matrix, `σ(·)` is an elementwise activation function of your choice, and the output weight matrix `W₂` is chosen by solving a linear least-squares problem, with `L₁` regularization.

(M2) as (M1) but with `L₂` regularization.

(A1) is an algorithm of the class of deflected subgradient methods, cf. also AdaGrad.

(A2) is a direct linear least-squares solver of your choice (Cholesky, QR, or SVD), applied to (M2).

*No off-the-shelf solvers allowed.*
