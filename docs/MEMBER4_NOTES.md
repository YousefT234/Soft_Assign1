# Member 4 – what I built and how to explain it

## Files
| File | What it does |
| --- | --- |
| `hybrid/SearchSpace.h` | Defines hyperparameter/architecture bounds and maps a `[0, 1]` `vector<double>` chromosome ↔ `NetworkConfig` |
| `hybrid/NeuroGeneticTuner.h` | Auxiliary Neuro-Genetic tuner built on Assignment 1's `GeneticAlgorithm<double>`, with fitness caching, divergence guard, and pluggable evaluator |
| `main/hybrid_main.cpp` | End-to-end experiment on `data/datasets/fetal_health.csv`: loads & splits data, trains baseline NN, runs GA tuner on Val Macro-F1, compares both on Test Set, and saves/reloads best model |
| `tests/test_member4.cpp` | Checks for encoding/decoding, feasibility, mock accuracy/MSE GA runs, real `make_nn_evaluator()` integration, and divergence guard (`test_member4`) |

## Chromosome encoding (`SearchSpace`)
Every gene is a `double` in `[0.0, 1.0]`, with length `5 + 2 * max_hidden_layers`:
- `gene[0]` → number of hidden layers (`min_hidden_layers .. max_hidden_layers`)
- `gene[1]` → learning rate on a **log10 scale** (`min_lr .. max_lr`)
- `gene[2]` → batch size (index into `batch_sizes`)
- `gene[3]` → epochs (`min_epochs .. max_epochs`)
- `gene[4]` → weight init (`auto`, `he`, `xavier`)
- `gene[5 + 2*h]`, `gene[5 + 2*h + 1]` → neurons and activation of hidden layer `h` (only the first `n_hidden` pairs are used)

## Integration strategy
- **Auxiliary Neuro-Genetic**: the GA from `ga/` optimizes the NN's architecture and hyperparameters before final training/testing.
- Once Members 2 (`fit`) and 3 (`data/`, `evaluate`) finish, `main/hybrid_main.cpp` just passes `NeuroGeneticTuner::make_nn_evaluator(X_train, y_train, X_val, y_val, "accuracy")` to `NeuroGeneticTuner`.

## Likely TA questions
- **Why normalize all genes to `[0, 1]`?** Every gene shares the same range, so we reuse Assignment 1's `MultiPointCrossover<double>` and `UniformFPMutation<double>(0.0, 1.0)` directly with no custom operators.
- **Why log scale for learning rate?** Learning rates span orders of magnitude (`1e-4` to `1e-1`). Linear scaling would spend 90% of the search in `[0.01, 0.1]` and barely test `1e-4 .. 1e-3`.
- **Why cache fitness by decoded `NetworkConfig`?** Elitism and skipped crossover re-evaluate identical chromosomes, and different continuous genes can decode to the same discrete architecture. Caching avoids re-training the same NN twice.
- **Why guard `is_feasible` inside `fitness_fn`?** `GeneticAlgorithm::evaluate()` calls `fitness_fn` even when `feasibility_fn` returns `false`, so the guard prevents building/training an invalid network.

## Live changes the TA may ask for
- **Swap GA operators:** call `tuner.set_selection(make_shared<RouletteWheelSelection<double>>())` or `tuner.set_replacement(make_shared<SteadyStateReplacement<double>>())`.
- **Add another hyperparameter (e.g., momentum):** add one gene to `SearchSpace`, bump `chromosome_length()` by 1, and decode it into `NetworkConfig`.
- **Switch between classification and regression:** change `output_activation`/`loss` in `SearchSpace` and set `GAParameters::opt_type` (`MAXIMIZE` for accuracy/F1, `MINIMIZE` for MSE/loss).
