#include <bits/stdc++.h>
#include "Dataset.h"
#include "Metrics.h"
#include "NeuroGeneticTuner.h"
using namespace std;

static void print_metrics_row(const string& label, const map<string, double>& m) {
    cout << left << setw(18) << label
         << fixed << setprecision(4)
         << " | Acc: " << setw(7) << m.at("accuracy")
         << " | Macro-F1: " << setw(7) << m.at("macro_f1")
         << " | Weighted-F1: " << setw(7) << m.at("weighted_f1")
         << " | CE Loss: " << setw(7) << m.at("cross_entropy") << "\n";
}

int main() {
    cout << "====================================================================\n";
    cout << "  Hybrid Neuro-Genetic System — Fetal Health CTG Classification\n";
    cout << "====================================================================\n\n";

    const string csv_path = "../data/datasets/fetal_health.csv";
    cout << "[Step 1] Loading dataset: " << csv_path << "\n";
    Dataset ds = Dataset::load_csv(csv_path, true, -1, ',', true, true);
    ds.print_info();

    DatasetSplit split = ds.split_and_scale(0.70, 0.15, ScalingMethod::ZSCORE, 42, true);
    split.print_summary();
    cout << "\n";

    cout << "[Step 2] Training Baseline Neural Network\n";
    NetworkConfig base_cfg;
    base_cfg.layer_sizes = {split.n_features(), 16, split.n_outputs()};
    base_cfg.activations = {"sigmoid", "softmax"};
    base_cfg.weight_init = "xavier";
    base_cfg.loss = "cross_entropy";
    base_cfg.learning_rate = 0.01;
    base_cfg.batch_size = 32;
    base_cfg.epochs = 40;
    base_cfg.seed = 42;

    NeuralNetwork base_net(base_cfg);
    base_net.summary();

    auto t0 = chrono::steady_clock::now();
    base_net.fit(split.X_train, split.y_train);
    double base_secs = chrono::duration<double>(chrono::steady_clock::now() - t0).count();

    auto base_val = base_net.evaluate(split.X_val, split.y_val);
    auto base_test = base_net.evaluate(split.X_test, split.y_test);
    cout << "Baseline training time: " << fixed << setprecision(2) << base_secs << " s\n";
    print_metrics_row("Baseline (Val)", base_val);
    print_metrics_row("Baseline (Test)", base_test);
    cout << "\n";

    cout << "[Step 3] Running Neuro-Genetic Hyperparameter & Architecture Search\n" << flush;
    SearchSpace space;
    space.input_size = split.n_features();
    space.output_size = split.n_outputs();
    space.output_activation = "softmax";
    space.loss = "cross_entropy";
    space.seed = 42;
    space.min_hidden_layers = 1;
    space.max_hidden_layers = 2;
    space.min_neurons = 8;
    space.max_neurons = 48;
    space.hidden_activations = {"relu", "tanh", "sigmoid"};
    space.weight_inits = {"auto", "he", "xavier"};
    space.min_lr = 1e-3;
    space.max_lr = 0.2;
    space.batch_sizes = {16, 32, 64};
    space.min_epochs = 20;
    space.max_epochs = 60;

    GAParameters gp;
    gp.pop_size = 10;
    gp.max_generations = 6;
    gp.crossover_rate = 0.8;
    gp.mutation_rate = 0.2;
    gp.elitism_count = 2;
    gp.opt_type = OptimizationType::MAXIMIZE;

    auto evaluator = NeuroGeneticTuner::make_nn_evaluator(
        split.X_train, split.y_train, split.X_val, split.y_val, "macro_f1", gp.opt_type);

    NeuroGeneticTuner tuner(space, gp, evaluator);
    TuneResult res = tuner.run(true);

    cout << "\nGA search finished in " << fixed << setprecision(2) << res.elapsed_seconds << " s"
         << " | unique evals: " << res.unique_evaluations
         << " | cache hits: " << res.cache_hits << "\n\n";

    cout << "[Step 4] Final Evaluation: Baseline vs. GA-Tuned NN (Unseen Test Set)\n";
    NeuralNetwork best_net(res.best_config);
    best_net.summary();
    best_net.fit(split.X_train, split.y_train);

    auto tuned_val = best_net.evaluate(split.X_val, split.y_val);
    auto tuned_test = best_net.evaluate(split.X_test, split.y_test);

    cout << "\n" << string(78, '-') << "\n";
    print_metrics_row("Baseline (Val)", base_val);
    print_metrics_row("GA-Tuned (Val)", tuned_val);
    cout << string(78, '-') << "\n";
    print_metrics_row("Baseline (Test)", base_test);
    print_metrics_row("GA-Tuned (Test)", tuned_test);
    cout << string(78, '-') << "\n";

    double delta_acc = (tuned_test.at("accuracy") - base_test.at("accuracy")) * 100.0;
    double delta_f1 = (tuned_test.at("macro_f1") - base_test.at("macro_f1")) * 100.0;
    cout << "Test improvement: Accuracy " << showpos << fixed << setprecision(2) << delta_acc
         << "% | Macro-F1 " << delta_f1 << "%" << noshowpos << "\n\n";

    vector<string> labels = {"Normal", "Suspect", "Pathol."};
    cout << "GA-Tuned Test Confusion Matrix:\n";
    auto cm = Metrics::confusion_matrix(split.y_test, best_net.predict(split.X_test));
    Metrics::print_confusion_matrix(cm, labels);

#ifdef PROJECT_ROOT_DIR
    const string model_path = string(PROJECT_ROOT_DIR) + "/best_fetal_health_model.json";
#else
    const string model_path = "best_fetal_health_model.json";
#endif
    best_net.save(model_path);
    NeuralNetwork reloaded = NeuralNetwork::load(model_path);
    auto reloaded_test = reloaded.evaluate(split.X_test, split.y_test);
    cout << "\nSaved best model to '" << model_path << "' | Reloaded Test Macro-F1: "
         << fixed << setprecision(4) << reloaded_test.at("macro_f1") << "\n";

    return 0;
}
