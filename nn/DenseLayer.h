#pragma once
#include <bits/stdc++.h>
#include "Matrix.h"
#include "Activations.h"
using namespace std;

class DenseLayer {
public:
    int n_in, n_out;
    shared_ptr<IActivation> activation;
    Matrix W, b;
    Matrix X, z, a;
    Matrix dW, db;

    DenseLayer(int n_in, int n_out, const string& activation_name, const string& weight_init, mt19937& rng)
        : n_in(n_in), n_out(n_out), activation(make_activation(activation_name)),
          W(n_in, n_out), b(1, n_out, 0.0) {
        init_weights(weight_init, rng);
    }

    void init_weights(string method, mt19937& rng) {
        if (method == "auto") method = (activation->name() == "relu") ? "he" : "xavier";
        double stddev;
        if (method == "he") stddev = sqrt(2.0 / n_in);
        else if (method == "xavier") stddev = sqrt(1.0 / n_in);
        else stddev = 0.01;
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

    Matrix backward(const Matrix& dA) {
        if (dA.rows != a.rows || dA.cols != n_out)
            throw invalid_argument("backward: dA is " + dA.shape() + ", expected " + a.shape());
        return backward_from_dz(dA.hadamard(activation->derivative(z)));
    }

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
