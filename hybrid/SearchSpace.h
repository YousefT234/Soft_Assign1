#pragma once
#include <bits/stdc++.h>
#include "NetworkConfig.h"
using namespace std;

// Defines the hyperparameter & architecture search space for the GA.  (Owner: Member 4)
// Chromosome layout: vector<double> with every gene normalized to [0.0, 1.0].
//   gene[0]           : number of hidden layers  (min_hidden_layers .. max_hidden_layers)
//   gene[1]           : learning rate            (log-uniform between min_lr and max_lr)
//   gene[2]           : batch size               (choice from batch_sizes)
//   gene[3]           : epochs                   (min_epochs .. max_epochs)
//   gene[4]           : weight init              (choice from weight_inits)
//   gene[5 + 2*h]     : neurons in hidden layer h (min_neurons .. max_neurons)
//   gene[5 + 2*h + 1] : activation of hidden layer h (choice from hidden_activations)
//
// Keeping every gene in [0.0, 1.0] lets us reuse MultiPointCrossover<double> and
// UniformFPMutation<double>(0.0, 1.0) directly from Assignment 1's GA toolbox.
struct SearchSpace {
    // Fixed problem settings (set once the dataset is chosen)
    int input_size = 4;
    int output_size = 3;
    string output_activation = "softmax";  // softmax | sigmoid | linear
    string loss = "cross_entropy";         // cross_entropy | mse
    unsigned seed = 42;

    // Tunable architecture & hyperparameter bounds
    int min_hidden_layers = 1;
    int max_hidden_layers = 3;
    int min_neurons = 4;
    int max_neurons = 64;
    vector<string> hidden_activations = {"relu", "tanh", "sigmoid"};
    vector<string> weight_inits = {"auto", "he", "xavier"};
    double min_lr = 1e-4;
    double max_lr = 1e-1;
    vector<int> batch_sizes = {8, 16, 32, 64};
    int min_epochs = 20;
    int max_epochs = 200;

    int chromosome_length() const {
        return 5 + 2 * max_hidden_layers;
    }

    void validate_space() const {
        if (input_size < 1 || output_size < 1)
            throw invalid_argument("input_size and output_size must be >= 1");
        if (min_hidden_layers < 1 || max_hidden_layers < min_hidden_layers)
            throw invalid_argument("Invalid hidden layer bounds");
        if (min_neurons < 1 || max_neurons < min_neurons)
            throw invalid_argument("Invalid neuron bounds");
        if (hidden_activations.empty() || weight_inits.empty() || batch_sizes.empty())
            throw invalid_argument("Choice lists cannot be empty");
        if (min_lr <= 0.0 || max_lr < min_lr)
            throw invalid_argument("Invalid learning rate bounds");
        if (min_epochs < 1 || max_epochs < min_epochs)
            throw invalid_argument("Invalid epoch bounds");
    }

    vector<double> random_chromosome(mt19937& rng) const {
        uniform_real_distribution<double> dist(0.0, 1.0);
        vector<double> genes(chromosome_length());
        for (double& g : genes) g = dist(rng);
        return genes;
    }

    bool is_feasible(const vector<double>& genes) const {
        if ((int)genes.size() != chromosome_length()) return false;
        for (double g : genes) {
            if (isnan(g) || g < 0.0 || g > 1.0) return false;
        }
        try {
            decode(genes).validate();
            return true;
        } catch (const exception&) {
            return false;
        }
    }

    NetworkConfig decode(const vector<double>& genes) const {
        if ((int)genes.size() != chromosome_length())
            throw invalid_argument("Chromosome length mismatch: expected " +
                                   to_string(chromosome_length()) + ", got " + to_string(genes.size()));

        NetworkConfig cfg;
        cfg.loss = loss;
        cfg.seed = seed;

        int n_hidden = decode_int(genes[0], min_hidden_layers, max_hidden_layers);
        cfg.learning_rate = decode_log(genes[1], min_lr, max_lr);
        cfg.batch_size = batch_sizes[decode_index(genes[2], batch_sizes.size())];
        cfg.epochs = decode_int(genes[3], min_epochs, max_epochs);
        cfg.weight_init = weight_inits[decode_index(genes[4], weight_inits.size())];

        cfg.layer_sizes.clear();
        cfg.activations.clear();
        cfg.layer_sizes.push_back(input_size);

        for (int h = 0; h < n_hidden; ++h) {
            int neurons = decode_int(genes[5 + 2 * h], min_neurons, max_neurons);
            const string& act = hidden_activations[decode_index(genes[5 + 2 * h + 1], hidden_activations.size())];
            cfg.layer_sizes.push_back(neurons);
            cfg.activations.push_back(act);
        }

        cfg.layer_sizes.push_back(output_size);
        cfg.activations.push_back(output_activation);
        return cfg;
    }

    // Encodes an existing NetworkConfig back into normalized [0, 1] genes (useful for seeding/tests)
    vector<double> encode(const NetworkConfig& cfg) const {
        vector<double> genes(chromosome_length(), 0.5);
        int n_hidden = max(min_hidden_layers, min(max_hidden_layers, (int)cfg.layer_sizes.size() - 2));

        genes[0] = encode_int(n_hidden, min_hidden_layers, max_hidden_layers);
        genes[1] = encode_log(cfg.learning_rate, min_lr, max_lr);
        genes[2] = encode_choice(cfg.batch_size, batch_sizes);
        genes[3] = encode_int(cfg.epochs, min_epochs, max_epochs);
        genes[4] = encode_choice(cfg.weight_init, weight_inits);

        for (int h = 0; h < n_hidden && h + 1 < (int)cfg.layer_sizes.size() - 1; ++h) {
            genes[5 + 2 * h] = encode_int(cfg.layer_sizes[h + 1], min_neurons, max_neurons);
            genes[5 + 2 * h + 1] = encode_choice(cfg.activations[h], hidden_activations);
        }
        return genes;
    }

private:
    static double clamp01(double x) {
        return max(0.0, min(1.0, x));
    }

    static int decode_int(double g, int lo, int hi) {
        g = clamp01(g);
        if (lo == hi) return lo;
        int val = lo + (int)floor(g * (hi - lo + 1));
        return min(hi, val);
    }

    static size_t decode_index(double g, size_t count) {
        g = clamp01(g);
        if (count <= 1) return 0;
        size_t idx = (size_t)floor(g * (double)count);
        return min(count - 1, idx);
    }

    static double decode_log(double g, double lo, double hi) {
        g = clamp01(g);
        if (lo == hi) return lo;
        double log_lo = log10(lo);
        double log_hi = log10(hi);
        return pow(10.0, log_lo + g * (log_hi - log_lo));
    }

    static double encode_int(int val, int lo, int hi) {
        if (lo == hi) return 0.5;
        val = max(lo, min(hi, val));
        return ((double)(val - lo) + 0.5) / (double)(hi - lo + 1);
    }

    static double encode_log(double val, double lo, double hi) {
        if (lo == hi) return 0.5;
        val = max(lo, min(hi, val));
        return clamp01((log10(val) - log10(lo)) / (log10(hi) - log10(lo)));
    }

    template <typename T>
    static double encode_choice(const T& val, const vector<T>& options) {
        if (options.size() <= 1) return 0.5;
        for (size_t i = 0; i < options.size(); ++i) {
            if (options[i] == val) return ((double)i + 0.5) / (double)options.size();
        }
        return 0.5;
    }
};
