#pragma once
#include <bits/stdc++.h>
#include "Matrix.h"
using namespace std;

// Activation functions.  (Owner: Member 1)
// Same pattern as the GA toolbox: an interface + one class per choice.
//   forward(z)    -> a = f(z)
//   derivative(z) -> f'(z), used by Member 2 in backpropagation
// z is the layer's pre-activation: z = X*W + b, shape (n_samples, n_neurons)
class IActivation {
public:
    virtual ~IActivation() = default;
    virtual Matrix forward(const Matrix& z) const = 0;
    virtual Matrix derivative(const Matrix& z) const = 0;
    virtual string name() const = 0;
};

class Sigmoid : public IActivation {
    static double sig(double x) {
        x = max(-500.0, min(500.0, x));  // stop exp() from overflowing
        return 1.0 / (1.0 + exp(-x));
    }
public:
    Matrix forward(const Matrix& z) const override { return z.apply(sig); }
    Matrix derivative(const Matrix& z) const override {
        return z.apply([](double x) { double s = sig(x); return s * (1.0 - s); });
    }
    string name() const override { return "sigmoid"; }
};

class ReLU : public IActivation {
public:
    Matrix forward(const Matrix& z) const override {
        return z.apply([](double x) { return max(0.0, x); });
    }
    Matrix derivative(const Matrix& z) const override {
        return z.apply([](double x) { return x > 0 ? 1.0 : 0.0; });
    }
    string name() const override { return "relu"; }
};

class Tanh : public IActivation {
public:
    Matrix forward(const Matrix& z) const override {
        return z.apply([](double x) { return tanh(x); });
    }
    Matrix derivative(const Matrix& z) const override {
        return z.apply([](double x) { double t = tanh(x); return 1.0 - t * t; });
    }
    string name() const override { return "tanh"; }
};

// Identity: output layer for regression
class Linear : public IActivation {
public:
    Matrix forward(const Matrix& z) const override { return z; }
    Matrix derivative(const Matrix& z) const override { return Matrix(z.rows, z.cols, 1.0); }
    string name() const override { return "linear"; }
};

// Turns each row into probabilities that sum to 1: output layer for multi-class classification
class Softmax : public IActivation {
public:
    Matrix forward(const Matrix& z) const override {
        Matrix a(z.rows, z.cols);
        for (int i = 0; i < z.rows; i++) {
            // subtract the row max first: same result, but exp() cannot overflow
            double mx = z(i, 0);
            for (int j = 1; j < z.cols; j++) mx = max(mx, z(i, j));
            double sum = 0.0;
            for (int j = 0; j < z.cols; j++) { a(i, j) = exp(z(i, j) - mx); sum += a(i, j); }
            for (int j = 0; j < z.cols; j++) a(i, j) /= sum;
        }
        return a;
    }
    // Softmax is always paired with cross-entropy loss. Together their gradient
    // simplifies to (y_pred - y_true), so backprop uses that directly.
    Matrix derivative(const Matrix&) const override {
        throw logic_error("Use softmax with cross-entropy: dL/dz = y_pred - y_true");
    }
    string name() const override { return "softmax"; }
};

// "relu" -> ReLU object, so a config can use plain strings
inline shared_ptr<IActivation> make_activation(string name) {
    transform(name.begin(), name.end(), name.begin(), ::tolower);
    if (name == "sigmoid") return make_shared<Sigmoid>();
    if (name == "relu") return make_shared<ReLU>();
    if (name == "tanh") return make_shared<Tanh>();
    if (name == "linear") return make_shared<Linear>();
    if (name == "softmax") return make_shared<Softmax>();
    throw invalid_argument("Unknown activation '" + name + "' (use sigmoid, relu, tanh, linear, softmax)");
}
