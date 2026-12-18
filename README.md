# Soft Computing (CS464) – Hybrid Neuro-Genetic System

Cairo University, FCAI – Soft Computing Course (Fall 2026). C++17, CMake, no external libraries.

## Layout

| Folder / File | What it holds |
| --- | --- |
| `ga/` | Reusable GA toolbox (from Assignment 1): selection, crossover, mutation, replacement, `GeneticAlgorithm<T>` |
| `nn/` | Neural network from scratch: `Matrix`, `Activations`, `NetworkConfig`, `DenseLayer`, `Loss`, `NeuralNetwork`, `ModelIO` |
| `data/` | Dataset loading, deduplication, stratified split, Z-score/Min-Max scaling, evaluation metrics; `data/datasets/fetal_health.csv` |
| `hybrid/` | Auxiliary Neuro-Genetic integration: `SearchSpace` (chromosome ↔ `NetworkConfig`) and `NeuroGeneticTuner` |
| `main/` | `hybrid_main.cpp`: entry point running the Baseline NN vs. GA-Tuned NN experiment on Fetal Health CTG data |
| `best_fetal_health_model.json` | Saved best GA-tuned model (17-digit JSON weights + config) |
| `Project_Report.pdf` | Project report, experiments, screenshots, initial design, and AI prompt log |

## Build and run

Open the folder in CLion and run the `hybrid` target, or from a terminal:

```bash
cmake -S . -B build
cmake --build build
cd build && ./hybrid
```

Headers are included by name only (`#include "NeuralNetwork.h"`, `#include "GeneticAlgorithm.h"`, `#include "Dataset.h"`, `#include "NeuroGeneticTuner.h"`); CMake adds `nn/`, `ga/`, `data/`, and `hybrid/` to the include path.
