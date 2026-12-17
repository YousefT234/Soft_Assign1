#pragma once
#include <bits/stdc++.h>
#include "Matrix.h"
#include "NetworkConfig.h"
#include "DenseLayer.h"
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
        (void)X;
        throw logic_error("NeuralNetwork::predict is Member 3's part");
    }
    map<string, double> evaluate(const Matrix& X, const Matrix& y) {
        (void)X; (void)y;
        throw logic_error("NeuralNetwork::evaluate is Member 3's part");
    }
    void save(const string& path) const {
        (void)path;
        throw logic_error("NeuralNetwork::save is Member 3's part");
    }
    static NeuralNetwork load(const string& path) {
        (void)path;
        throw logic_error("NeuralNetwork::load is Member 3's part");
    }
};
