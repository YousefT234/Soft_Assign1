// Standalone checks for Member 4's part: SearchSpace encoding/decoding and NeuroGeneticTuner.
// Does NOT depend on Member 2 (fit/backward) or Member 3 (data/evaluate); uses mock evaluators
// and Member 1's NeuralNetwork::forward() to verify everything end-to-end.
// Build target: test_member4   (see CMakeLists.txt)
#include <bits/stdc++.h>
#include "NeuroGeneticTuner.h"
using namespace std;

static int failures = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (cond) cout << "  ok   " << #cond << "\n";                   \
        else { cout << "  FAIL " << #cond << "\n"; failures++; }        \
    } while (0)

static bool near(double a, double b, double eps = 1e-6) { return fabs(a - b) < eps; }

int main() {
    cout << "1. SearchSpace decoding & boundary values\n";
    SearchSpace space;
    space.input_size = 4;
    space.output_size = 3;
    space.output_activation = "softmax";
    space.loss = "cross_entropy";
    space.min_hidden_layers = 1;
    space.max_hidden_layers = 3;
    space.min_neurons = 4;
    space.max_neurons = 64;
    space.min_lr = 1e-4;
    space.max_lr = 1e-1;

    CHECK(space.chromosome_length() == 5 + 2 * 3);

    vector<double> zeros(space.chromosome_length(), 0.0);
    vector<double> ones(space.chromosome_length(), 1.0);
    vector<double> mids(space.chromosome_length(), 0.5);

    NetworkConfig c_min = space.decode(zeros);
    NetworkConfig c_max = space.decode(ones);
    NetworkConfig c_mid = space.decode(mids);

    CHECK(c_min.layer_sizes.size() == 3 && c_min.layer_sizes[1] == 4);
    CHECK(c_max.layer_sizes.size() == 5 && c_max.layer_sizes[1] == 64);
    CHECK(near(c_min.learning_rate, 1e-4));
    CHECK(near(c_max.learning_rate, 1e-1));
    CHECK(near(c_mid.learning_rate, sqrt(1e-4 * 1e-1)));  // geometric mean on log scale
    CHECK(c_min.batch_size == 8 && c_max.batch_size == 64);
    CHECK(c_min.epochs == 20 && c_max.epochs == 200);
    CHECK(c_min.activations.back() == "softmax" && c_max.activations.back() == "softmax");

    cout << "2. Random chromosomes decode to valid NeuralNetworks\n";
    mt19937 rng(123);
    bool all_valid = true;
    Matrix X_sample(3, 4, 0.5);
    for (int i = 0; i < 20; ++i) {
        auto genes = space.random_chromosome(rng);
        if (!space.is_feasible(genes)) { all_valid = false; break; }
        NetworkConfig cfg = space.decode(genes);
        NeuralNetwork net(cfg);
        Matrix out = net.forward(X_sample);
        if (out.rows != 3 || out.cols != 3) { all_valid = false; break; }
    }
    CHECK(all_valid);

    cout << "3. Feasibility rejects invalid chromosomes\n";
    CHECK(!space.is_feasible(vector<double>{0.5, 0.5}));  // wrong length
    vector<double> bad_low = mids;  bad_low[1] = -0.1;
    vector<double> bad_high = mids; bad_high[2] = 1.2;
    CHECK(!space.is_feasible(bad_low));
    CHECK(!space.is_feasible(bad_high));

    cout << "4. Encode -> Decode round-trip\n";
    NetworkConfig target;
    target.layer_sizes = {4, 16, 32, 3};
    target.activations = {"tanh", "relu", "softmax"};
    target.weight_init = "xavier";
    target.loss = "cross_entropy";
    target.learning_rate = 0.01;
    target.batch_size = 32;
    target.epochs = 100;
    auto encoded = space.encode(target);
    CHECK(space.is_feasible(encoded));
    NetworkConfig decoded = space.decode(encoded);
    CHECK(decoded.layer_sizes == target.layer_sizes);
    CHECK(decoded.activations == target.activations);
    CHECK(decoded.weight_init == target.weight_init);
    CHECK(decoded.batch_size == target.batch_size);
    CHECK(decoded.epochs == target.epochs);
    CHECK(near(decoded.learning_rate, target.learning_rate, 1e-5));

    cout << "5. NeuroGeneticTuner (MAXIMIZE mock validation accuracy)\n";
    // Synthetic score peaking near: 2 hidden layers, ~32 neurons, relu, lr ~ 0.01, batch 32
    auto mock_accuracy = [](const NetworkConfig& cfg) {
        double score = 1.0;
        int n_hidden = (int)cfg.layer_sizes.size() - 2;
        score -= 0.15 * abs(n_hidden - 2);
        score -= 0.005 * abs(cfg.layer_sizes[1] - 32);
        score -= 0.10 * fabs(log10(cfg.learning_rate) - log10(0.01));
        if (cfg.activations[0] != "relu") score -= 0.10;
        if (cfg.batch_size != 32) score -= 0.05;
        return max(0.0, score);
    };

    GAParameters gp;
    gp.pop_size = 24;
    gp.max_generations = 30;
    gp.crossover_rate = 0.8;
    gp.mutation_rate = 0.15;
    gp.elitism_count = 2;
    gp.opt_type = OptimizationType::MAXIMIZE;

    NeuroGeneticTuner tuner(space, gp, mock_accuracy);
    TuneResult res = tuner.run(false);
    cout << "   best mock accuracy = " << fixed << setprecision(4) << res.best_score
         << " | evals = " << res.unique_evaluations
         << " | cache_hits = " << res.cache_hits << "\n";
    CHECK(res.feasible);
    CHECK(res.best_score > 0.90);
    CHECK(res.cache_hits > 0);
    // Verify winning config builds a working NN
    NeuralNetwork best_net(res.best_config);
    CHECK(best_net.forward(X_sample).cols == 3);

    cout << "6. NeuroGeneticTuner (MINIMIZE mock regression MSE)\n";
    SearchSpace reg_space;
    reg_space.input_size = 5;
    reg_space.output_size = 1;
    reg_space.output_activation = "linear";
    reg_space.loss = "mse";
    reg_space.max_hidden_layers = 2;

    auto mock_mse = [](const NetworkConfig& cfg) {
        double err = 0.01;
        err += 0.5 * fabs(log10(cfg.learning_rate) - log10(0.005));
        err += 0.02 * abs(cfg.layer_sizes[1] - 24);
        if (cfg.activations[0] != "tanh") err += 0.25;
        return err;
    };

    GAParameters reg_gp = gp;
    reg_gp.opt_type = OptimizationType::MINIMIZE;
    NeuroGeneticTuner reg_tuner(reg_space, reg_gp, mock_mse);
    TuneResult reg_res = reg_tuner.run(false);
    cout << "   best mock MSE = " << fixed << setprecision(4) << reg_res.best_score
         << " | evals = " << reg_res.unique_evaluations
         << " | cache_hits = " << reg_res.cache_hits << "\n";
    CHECK(reg_res.feasible);
    CHECK(reg_res.best_score < 0.15);
    NeuralNetwork reg_net(reg_res.best_config);
    CHECK(reg_net.forward(Matrix(2, 5, 1.0)).cols == 1);

    cout << "7. Real NN integration via make_nn_evaluator() + divergence guard\n";
    // Tiny 2-class linearly separable dataset: class 0 if x0 + x1 < 0, class 1 otherwise
    Matrix X_tr(vector<vector<double>>{
        {-2.0, -1.0}, {-1.5, -2.0}, {-1.0, -1.5}, {-2.5, -0.5},
        { 2.0,  1.0}, { 1.5,  2.0}, { 1.0,  1.5}, { 2.5,  0.5}
    });
    Matrix y_tr(vector<vector<double>>{
        {1, 0}, {1, 0}, {1, 0}, {1, 0},
        {0, 1}, {0, 1}, {0, 1}, {0, 1}
    });
    Matrix X_va(vector<vector<double>>{{-1.2, -1.0}, {1.2, 1.0}, {-0.8, -1.4}, {0.9, 1.3}});
    Matrix y_va(vector<vector<double>>{{1, 0}, {0, 1}, {1, 0}, {0, 1}});

    SearchSpace tiny_space;
    tiny_space.input_size = 2;
    tiny_space.output_size = 2;
    tiny_space.output_activation = "softmax";
    tiny_space.loss = "cross_entropy";
    tiny_space.min_hidden_layers = 1;
    tiny_space.max_hidden_layers = 2;
    tiny_space.min_neurons = 4;
    tiny_space.max_neurons = 12;
    tiny_space.min_lr = 0.01;
    tiny_space.max_lr = 0.2;
    tiny_space.batch_sizes = {4, 8};
    tiny_space.min_epochs = 20;
    tiny_space.max_epochs = 40;

    GAParameters tiny_gp;
    tiny_gp.pop_size = 6;
    tiny_gp.max_generations = 3;
    tiny_gp.elitism_count = 1;
    tiny_gp.opt_type = OptimizationType::MAXIMIZE;

    auto real_eval = NeuroGeneticTuner::make_nn_evaluator(X_tr, y_tr, X_va, y_va, "macro_f1", tiny_gp.opt_type);
    NeuroGeneticTuner real_tuner(tiny_space, tiny_gp, real_eval);
    TuneResult real_res = real_tuner.run(false);
    CHECK(real_res.feasible);
    CHECK(real_res.best_score >= 0.99);

    // Divergence guard check: linear + MSE with high lr diverges and must return 1e9 (MINIMIZE) instead of NaN
    Matrix X_div(vector<vector<double>>{{1.0, 2.0}, {2.0, 3.0}, {3.0, 4.0}, {4.0, 5.0}});
    Matrix y_div(vector<vector<double>>{{3.0}, {5.0}, {7.0}, {9.0}});
    NetworkConfig div_cfg;
    div_cfg.layer_sizes = {2, 6, 1};
    div_cfg.activations = {"relu", "linear"};
    div_cfg.loss = "mse";
    div_cfg.learning_rate = 100.0;
    div_cfg.batch_size = 4;
    div_cfg.epochs = 50;
    auto div_eval = NeuroGeneticTuner::make_nn_evaluator(
        X_div, y_div, X_div, y_div, "mse", OptimizationType::MINIMIZE);
    double div_score = div_eval(div_cfg);
    CHECK(isfinite(div_score) && div_score >= 1e8);

    cout << "\n" << (failures == 0 ? "All Member 4 checks passed." : to_string(failures) + " check(s) FAILED") << "\n";
    return failures == 0 ? 0 : 1;
}
