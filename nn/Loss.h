#pragma once
#include <bits/stdc++.h>
#include "Matrix.h"
using namespace std;

// Loss functions (Member 2). Both are averaged over the batch.
class ILoss {
public:
    virtual ~ILoss() = default;
    virtual double compute(const Matrix& y_pred, const Matrix& y_true) const = 0;
    virtual Matrix gradient(const Matrix& y_pred, const Matrix& y_true) const = 0;  // dL/dy_pred
    virtual string name() const = 0;
};

inline void check_same_shape(const Matrix& p, const Matrix& y, const string& who) {
    if (p.rows != y.rows || p.cols != y.cols)
        throw invalid_argument(who + ": y_pred " + p.shape() + " and y_true " + y.shape() + " differ");
}

// L = mean (p - y)^2
class MSELoss : public ILoss {
public:
    double compute(const Matrix& p, const Matrix& y) const override {
        check_same_shape(p, y, "MSE");
        double s = 0.0;
        for (size_t i = 0; i < p.data.size(); i++) s += (p.data[i] - y.data[i]) * (p.data[i] - y.data[i]);
        return s / p.data.size();
    }
    Matrix gradient(const Matrix& p, const Matrix& y) const override {
        check_same_shape(p, y, "MSE");
        Matrix g(p.rows, p.cols);
        for (size_t i = 0; i < p.data.size(); i++) g.data[i] = 2.0 * (p.data[i] - y.data[i]) / p.data.size();
        return g;
    }
    string name() const override { return "mse"; }
};

// Categorical (softmax): L = -1/m sum y log p
// Binary (sigmoid):      L = -1/m sum [y log p + (1-y) log(1-p)]
class CrossEntropyLoss : public ILoss {
    bool binary;
    static double clip(double p) { return min(1.0 - 1e-12, max(1e-12, p)); }  // avoid log(0)
public:
    explicit CrossEntropyLoss(bool binary = false) : binary(binary) {}

    double compute(const Matrix& p, const Matrix& y) const override {
        check_same_shape(p, y, "cross-entropy");
        double s = 0.0;
        for (size_t i = 0; i < p.data.size(); i++) {
            double q = clip(p.data[i]);
            s += y.data[i] * log(q);
            if (binary) s += (1.0 - y.data[i]) * log(1.0 - q);
        }
        return -s / p.rows;
    }
    Matrix gradient(const Matrix& p, const Matrix& y) const override {
        check_same_shape(p, y, "cross-entropy");
        Matrix g(p.rows, p.cols);
        for (size_t i = 0; i < p.data.size(); i++) {
            double q = clip(p.data[i]);
            g.data[i] = (binary ? (q - y.data[i]) / (q * (1.0 - q)) : -y.data[i] / q) / p.rows;
        }
        return g;
    }
    string name() const override { return binary ? "binary_cross_entropy" : "cross_entropy"; }
};

inline shared_ptr<ILoss> make_loss(const string& name, const string& output_activation) {
    if (name == "mse") return make_shared<MSELoss>();
    if (name == "cross_entropy") return make_shared<CrossEntropyLoss>(output_activation == "sigmoid");
    throw invalid_argument("Unknown loss '" + name + "' (use mse or cross_entropy)");
}
