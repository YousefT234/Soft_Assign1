#pragma once
#include <bits/stdc++.h>
#include "Matrix.h"
#include "NetworkConfig.h"
#include "DenseLayer.h"
#include "ModelIO.h"
#include "Metrics.h"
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
    void backward(const Matrix& y_true) {
        (void)y_true;
        throw logic_error("NeuralNetwork::backward is Member 2's part");
    }
    vector<double> fit(const Matrix& X_train, const Matrix& y_train) {
        (void)X_train; (void)y_train;
        throw logic_error("NeuralNetwork::fit is Member 2's part");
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
