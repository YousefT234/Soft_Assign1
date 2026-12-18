#pragma once
#include <bits/stdc++.h>
#include "GeneticAlgorithm.h"
#include "Selection.h"
#include "Crossover.h"
#include "Mutation.h"
#include "Replacement.h"
#include "NeuralNetwork.h"
#include "SearchSpace.h"
using namespace std;

// Result returned after running the Neuro-Genetic hyperparameter search.  (Owner: Member 4)
struct TuneResult {
    NetworkConfig best_config;
    double best_score = 0.0;
    bool feasible = false;
    vector<double> best_genes;
    int unique_evaluations = 0;
    int cache_hits = 0;
    double elapsed_seconds = 0.0;
};

// Auxiliary Neuro-Genetic tuner built directly on Assignment 1's GeneticAlgorithm<double>.
// Given a SearchSpace, GAParameters, and any ConfigEvaluator callback:
//   - encodes/decodes chromosomes <-> NetworkConfig via SearchSpace
//   - caches evaluated configs so identical decoded networks are not re-trained
//   - supports both MAXIMIZE (e.g. validation accuracy/F1) and MINIMIZE (e.g. validation MSE/loss)
class NeuroGeneticTuner {
public:
    using ConfigEvaluator = function<double(const NetworkConfig&)>;

private:
    SearchSpace space;
    GAParameters params;
    ConfigEvaluator evaluator;

    shared_ptr<ISelection<double>> selection_op;
    shared_ptr<ICrossover<double>> crossover_op;
    shared_ptr<IMutation<double>> mutation_op;
    shared_ptr<IReplacement<double>> replacement_op;

    static string config_cache_key(const NetworkConfig& cfg) {
        ostringstream os;
        for (int n : cfg.layer_sizes) os << n << ",";
        os << "|";
        for (const string& a : cfg.activations) os << a << ",";
        os << "|" << cfg.weight_init << "|" << cfg.loss
           << "|" << fixed << setprecision(6) << cfg.learning_rate
           << "|" << cfg.epochs << "|" << cfg.batch_size << "|" << cfg.seed;
        return os.str();
    }

public:
    NeuroGeneticTuner(SearchSpace s, GAParameters p, ConfigEvaluator eval_fn)
        : space(move(s)), params(p), evaluator(move(eval_fn)) {
        space.validate_space();
        params.chromosome_length = space.chromosome_length();

        // Sensible defaults using Assignment 1's GA toolbox operators
        selection_op = make_shared<TournamentSelection<double>>(3);
        crossover_op = make_shared<MultiPointCrossover<double>>(2);
        mutation_op = make_shared<UniformFPMutation<double>>(0.0, 1.0);
        replacement_op = make_shared<ElitistGenerationalReplacement<double>>(params.elitism_count);
    }

    // Optional operator overrides (Strategy Pattern from the GA toolbox)
    void set_selection(shared_ptr<ISelection<double>> op) { selection_op = move(op); }
    void set_crossover(shared_ptr<ICrossover<double>> op) { crossover_op = move(op); }
    void set_mutation(shared_ptr<IMutation<double>> op) { mutation_op = move(op); }
    void set_replacement(shared_ptr<IReplacement<double>> op) { replacement_op = move(op); }

    TuneResult run(bool verbose = false) {
        unordered_map<string, double> cache;
        int unique_evals = 0;
        int cache_hits = 0;

        const double bad_score = (params.opt_type == OptimizationType::MINIMIZE) ? 1e9 : -1e9;

        auto feasibility_fn = [&](const vector<double>& genes) {
            return space.is_feasible(genes);
        };

        // GeneticAlgorithm::evaluate() calls fitness_fn even when infeasible,
        // so we guard invalid chromosomes here before invoking the evaluator.
        auto fitness_fn = [&](const vector<double>& genes) {
            if (!space.is_feasible(genes)) return bad_score;
            NetworkConfig cfg = space.decode(genes);
            string key = config_cache_key(cfg);
            auto it = cache.find(key);
            if (it != cache.end()) {
                cache_hits++;
                return it->second;
            }
            double score = evaluator(cfg);
            cache[key] = score;
            unique_evals++;
            return score;
        };

        auto init_fn = [&](int /*length*/, mt19937& rng) {
            return space.random_chromosome(rng);
        };

        GeneticAlgorithm<double> ga(params, fitness_fn, feasibility_fn, init_fn);
        ga.set_selection(selection_op);
        ga.set_crossover(crossover_op);
        ga.set_mutation(mutation_op);
        ga.set_replacement(replacement_op);

        auto t0 = chrono::steady_clock::now();
        ga.run(verbose);
        double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t0).count();

        Individual<double> best = ga.get_best_solution();
        TuneResult res;
        res.best_genes = best.genes;
        res.best_score = best.raw_fitness;
        res.feasible = best.is_feasible;
        res.unique_evaluations = unique_evals;
        res.cache_hits = cache_hits;
        res.elapsed_seconds = elapsed;
        if (best.is_feasible) {
            res.best_config = space.decode(best.genes);
        }
        return res;
    }

    // Ready-to-use evaluator for final integration once Members 2 (fit) and 3 (evaluate) finish.
    // metric_name must match a key returned by NeuralNetwork::evaluate() (e.g. "accuracy", "mse").
    static ConfigEvaluator make_nn_evaluator(const Matrix& X_train,
                                             const Matrix& y_train,
                                             const Matrix& X_val,
                                             const Matrix& y_val,
                                             const string& metric_name) {
        return [&X_train, &y_train, &X_val, &y_val, metric_name](const NetworkConfig& cfg) {
            NeuralNetwork net(cfg);
            net.fit(X_train, y_train);
            auto metrics = net.evaluate(X_val, y_val);
            auto it = metrics.find(metric_name);
            if (it == metrics.end())
                throw invalid_argument("Metric '" + metric_name + "' not found in NeuralNetwork::evaluate()");
            return it->second;
        };
    }
};
