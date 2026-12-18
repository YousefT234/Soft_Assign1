#pragma once
#include <bits/stdc++.h>
#include "Matrix.h"
#include "NetworkConfig.h"
#include "DenseLayer.h"
#include "ModelIO.h"
#include "Metrics.h"
#include "Loss.h"
using namespace std;

// The network.  (Members 1 + 2, with methods for Member 3)
//   Member 1: build the architecture from a config, forward pass
//   Member 2: backward(), fit()
//   Member 3: predict(), evaluate(), save(), load()
class NeuralNetwork {
public:
    NetworkConfig config;
    vector<DenseLayer> layers;

    explicit NeuralNetwork(const NetworkConfig& cfg) : config(cfg) {
        config.validate();
        mt19937 rng(config.seed);
        const auto& s = config.layer_sizes;
        // layer i connects s[i] -> s[i+1]
        for (size_t i = 0; i + 1 < s.size(); i++)
            layers.emplace_back(s[i], s[i + 1], config.activations[i], config.weight_init, rng);
    }

    // ---------- Member 1: forward propagation ----------
    // Pass X through every layer in order; return the last layer's output
    Matrix forward(const Matrix& X) {
        Matrix out = X;
        for (auto& layer : layers) out = layer.forward(out);
        return out;
    }

    int n_params() const {
        int total = 0;
        for (const auto& l : layers) total += l.n_params();
        return total;
    }

    void summary() const {
        cout << "Network summary\n" << string(50, '-') << "\n";
        cout << "Input: " << config.layer_sizes[0] << " features\n";
        for (size_t i = 0; i < layers.size(); i++) cout << "Layer " << i + 1 << ": " << layers[i].describe() << "\n";
        cout << string(50, '-') << "\n";
        cout << "Total parameters: " << n_params() << "\n";
        cout << config.to_string_summary() << "\n";
    }

    // ---------- Member 2 ----------
    vector<double> loss_history;  // one value per epoch
    bool diverged = false;        // set when the loss becomes inf/nan (lr too high)
    int print_every = 0;          // 0 = silent

    string output_activation() const { return layers.back().activation->name(); }

    void check_loss_pairing() const {
        string out = output_activation();
        if (config.loss == "cross_entropy" && out != "softmax" && out != "sigmoid")
            throw invalid_argument("cross_entropy needs a softmax or sigmoid output layer, got " + out);
        if (config.loss == "mse" && out == "softmax")
            throw invalid_argument("softmax output needs cross_entropy loss, not mse");
    }

    double compute_loss(const Matrix& X, const Matrix& y) {
        return make_loss(config.loss, output_activation())->compute(forward(X), y);
    }

    // Call after forward() on the same batch. Fills dW, db in every layer.
    void backward(const Matrix& y_true) {
        DenseLayer& out = layers.back();
        if (y_true.rows != out.a.rows || y_true.cols != out.a.cols)
            throw invalid_argument("backward: y_true is " + y_true.shape() + ", output is " + out.a.shape());
        check_loss_pairing();

        Matrix grad;
        if (config.loss == "cross_entropy") {
            // softmax/sigmoid + cross-entropy simplifies to dZ = (p - y) / m
            Matrix dZ = out.a;
            for (size_t k = 0; k < dZ.data.size(); k++) dZ.data[k] = (dZ.data[k] - y_true.data[k]) / out.a.rows;
            grad = out.backward_from_dz(dZ);
        } else {
            grad = out.backward(make_loss(config.loss, output_activation())->gradient(out.a, y_true));
        }
        for (int i = (int)layers.size() - 2; i >= 0; i--) grad = layers[i].backward(grad);
    }

    // Mini-batch gradient descent. Returns the training loss of each epoch.
    vector<double> fit(const Matrix& X_train, const Matrix& y_train) {
        if (X_train.rows == 0 || X_train.rows != y_train.rows)
            throw invalid_argument("fit: X_train has " + to_string(X_train.rows) + " rows, y_train has " +
                                   to_string(y_train.rows));
        if (X_train.cols != config.layer_sizes.front())
            throw invalid_argument("fit: expected " + to_string(config.layer_sizes.front()) + " features, got " +
                                   to_string(X_train.cols));
        if (y_train.cols != config.layer_sizes.back())
            throw invalid_argument("fit: expected " + to_string(config.layer_sizes.back()) + " outputs, got " +
                                   to_string(y_train.cols));
        check_loss_pairing();

        auto loss = make_loss(config.loss, output_activation());
        int m = X_train.rows, bs = min(config.batch_size, m);
        vector<int> order(m);
        iota(order.begin(), order.end(), 0);
        mt19937 rng(config.seed + 1);

        loss_history.clear();
        diverged = false;
        for (int epoch = 1; epoch <= config.epochs; epoch++) {
            shuffle(order.begin(), order.end(), rng);
            double total = 0.0;
            for (int start = 0; start < m; start += bs) {
                int end = min(start + bs, m);
                Matrix Xb = take_rows(X_train, order, start, end);
                Matrix yb = take_rows(y_train, order, start, end);
                total += loss->compute(forward(Xb), yb) * (end - start);
                backward(yb);
                for (auto& layer : layers) layer.update(config.learning_rate);
            }
            loss_history.push_back(total / m);

            if (!isfinite(loss_history.back())) {  // don't throw: the GA keeps going with other configs
                diverged = true;
                break;
            }
            if (print_every > 0 && (epoch == 1 || epoch % print_every == 0))
                cout << "Epoch " << epoch << "/" << config.epochs << "  loss = " << loss_history.back() << "\n";
        }
        return loss_history;
    }

    static Matrix take_rows(const Matrix& M, const vector<int>& order, int start, int end) {
        Matrix out(end - start, M.cols);
        for (int i = start; i < end; i++)
            copy_n(M.data.begin() + (size_t)order[i] * M.cols, M.cols, out.data.begin() + (size_t)(i - start) * M.cols);
        return out;
    }

    // ---------- Member 3 ----------
    Matrix predict(const Matrix& X) {
        if (X.rows == 0)
            throw invalid_argument("NeuralNetwork::predict: X must have at least 1 sample");
        return forward(X);
    }

    vector<int> predict_classes(const Matrix& X) {
        return Metrics::to_class_indices(predict(X));
    }

    map<string, double> evaluate(const Matrix& X, const Matrix& y) {
        if (X.rows == 0)
            throw invalid_argument("NeuralNetwork::evaluate: X must have at least 1 sample");
        Matrix y_pred = predict(X);
        return Metrics::evaluate(y, y_pred, config.loss, config.activations.back());
    }

    void save(const string& path) const {
        ModelIO::save(path, config, layers);
    }

    static NeuralNetwork load(const string& path) {
        NetworkConfig cfg;
        vector<pair<Matrix, Matrix>> params;
        ModelIO::load(path, cfg, params);

        NeuralNetwork net(cfg);
        if (params.size() != net.layers.size())
            throw runtime_error("NeuralNetwork::load: layer count mismatch");
        for (size_t i = 0; i < net.layers.size(); ++i) {
            net.layers[i].W = move(params[i].first);
            net.layers[i].b = move(params[i].second);
        }
        return net;
    }
};
