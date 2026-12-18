#pragma once
#include <bits/stdc++.h>
#include "Matrix.h"
#include "Activations.h"
using namespace std;

// Fully connected layer.  (Owner: Member 1; backward() by Member 2)
// n_in inputs, n_out neurons:
//   W : (n_in x n_out)   b : (1 x n_out)
// Forward for a batch X of shape (n_samples x n_in):
//   z = X*W + b      (n_samples x n_out)
//   a = f(z)         (n_samples x n_out)
class DenseLayer {
public:
    int n_in, n_out;
    shared_ptr<IActivation> activation;
    Matrix W, b;

    // Saved by forward() because backprop needs them (Member 2)
    Matrix X, z, a;

    // Gradients, filled by backward() (Member 2)
    Matrix dW, db;

    DenseLayer(int n_in, int n_out, const string& activation_name, const string& weight_init, mt19937& rng)
        : n_in(n_in), n_out(n_out), activation(make_activation(activation_name)),
          W(n_in, n_out), b(1, n_out, 0.0) {
        init_weights(weight_init, rng);
    }

    // Small random weights so each neuron learns something different.
    // If all weights were equal, every neuron would get the same gradient
    // and they would stay identical forever.
    void init_weights(string method, mt19937& rng) {
        if (method == "auto") method = (activation->name() == "relu") ? "he" : "xavier";
        double stddev;
        if (method == "he") stddev = sqrt(2.0 / n_in);           // suits ReLU
        else if (method == "xavier") stddev = sqrt(1.0 / n_in);  // suits sigmoid / tanh / softmax
        else stddev = 0.01;                                      // "random"
        normal_distribution<double> dist(0.0, stddev);
        for (double& w : W.data) w = dist(rng);
    }

    Matrix forward(const Matrix& input) {
        if (input.cols != n_in)
            throw invalid_argument("Layer expects " + to_string(n_in) + " features, got " + to_string(input.cols));
        X = input;
        z = (X * W).add_row_vector(b);
        a = activation->forward(z);
        return a;
    }

    // ---------- Member 2 ----------
    // dZ = dA (.) f'(z)
    Matrix backward(const Matrix& dA) {
        if (dA.rows != a.rows || dA.cols != n_out)
            throw invalid_argument("backward: dA is " + dA.shape() + ", expected " + a.shape());
        return backward_from_dz(dA.hadamard(activation->derivative(z)));
    }

    // dW = X^T * dZ, db = column sums of dZ, returns dX = dZ * W^T for the previous layer
    Matrix backward_from_dz(const Matrix& dZ) {
        dW = X.transpose() * dZ;
        db = Matrix(1, n_out, 0.0);
        for (int i = 0; i < dZ.rows; i++)
            for (int j = 0; j < n_out; j++) db(0, j) += dZ(i, j);
        return dZ * W.transpose();
    }

    void update(double lr) {
        for (size_t k = 0; k < W.data.size(); k++) W.data[k] -= lr * dW.data[k];
        for (size_t k = 0; k < b.data.size(); k++) b.data[k] -= lr * db.data[k];
    }

    int n_params() const { return n_in * n_out + n_out; }

    string describe() const {
        return "Dense(" + to_string(n_in) + " -> " + to_string(n_out) + ", " + activation->name() +
               ", params=" + to_string(n_params()) + ")";
    }
};
