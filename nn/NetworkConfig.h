#pragma once
#include <bits/stdc++.h>
#include "Activations.h"
using namespace std;

struct NetworkConfig {
    vector<int> layer_sizes = {4, 8, 3};
    vector<string> activations = {"relu", "softmax"};
    string weight_init = "auto";

    string loss = "cross_entropy";
    double learning_rate = 0.01;
    int epochs = 100;
    int batch_size = 32;

    unsigned seed = 42;

    void validate() const {
        if (layer_sizes.size() < 2) throw invalid_argument("Need at least an input and an output layer");
        for (int n : layer_sizes)
            if (n < 1) throw invalid_argument("Every layer needs at least 1 neuron");
        if (activations.size() != layer_sizes.size() - 1)
            throw invalid_argument(to_string(layer_sizes.size() - 1) +
                                   " activations expected (one per layer after the input), got " +
                                   to_string(activations.size()));
        for (size_t i = 0; i < activations.size(); i++) {
            make_activation(activations[i]);
            if (activations[i] == "softmax" && i + 1 != activations.size())
                throw invalid_argument("softmax is only allowed in the output layer");
        }
        if (loss != "mse" && loss != "cross_entropy") throw invalid_argument("loss must be mse or cross_entropy");
        if (weight_init != "auto" && weight_init != "he" && weight_init != "xavier" && weight_init != "random")
            throw invalid_argument("weight_init must be auto, he, xavier or random");
        if (learning_rate <= 0) throw invalid_argument("learning_rate must be > 0");
        if (epochs < 1 || batch_size < 1) throw invalid_argument("epochs and batch_size must be >= 1");
    }

    string to_string_summary() const {
        ostringstream os;
        os << "loss=" << loss << ", lr=" << learning_rate << ", epochs=" << epochs
           << ", batch_size=" << batch_size << ", init=" << weight_init << ", seed=" << seed;
        return os.str();
    }
};
