# Soft Computing – GA toolbox and hybrid neuro-genetic project

Cairo University, FCAI – Soft Computing course. C++17, CMake, no external libraries.

## Layout

| Folder | What it holds | Owner |
| --- | --- | --- |
| `ga/` | GA toolbox (Assignment 1, Part 1): selection, crossover, mutation, replacement, `GeneticAlgorithm<T>` | Assignment 1 |
| `assignment1/` | CVRP solver (Assignment 1, Part 2), kept as submitted | Assignment 1 |
| `nn/` | Neural network from scratch (Project, Part 1) | Members 1, 2, 3 |
| `data/` | Dataset loading, normalisation, split, metrics; `data/datasets/` holds the CSV files | Member 3 |
| `hybrid/` | GA + NN integration: chromosome ↔ `NetworkConfig`, fitness function | Member 4 |
| `apps/` | `hybrid_main.cpp`: entry point of the project | All |
| `tests/` | One test file per member | Each member |
| `docs/` | Per-member notes for the discussion | Each member |
| `report/` | Initial design (before AI), AI prompt log, screenshots | All |

The submitted Assignment 1 version is tagged `assignment1-final`.

## Build and run

Open the folder in CLion and pick a target, or from a terminal:

```
cmake -S . -B build
cmake --build build
./build/test_member1
./build/test_member2
./build/hybrid
./build/cvrp
```

| Target | Source |
| --- | --- |
| `hybrid` | `apps/hybrid_main.cpp` |
| `cvrp` | `assignment1/main.cpp` |
| `test_member1` | `tests/test_member1.cpp` |
| `test_member2` | `tests/test_member2.cpp` |

Headers are included by name only (`#include "NeuralNetwork.h"`, `#include "GeneticAlgorithm.h"`); CMake adds `nn/` and `ga/` to the include path.

## Adding your part

1. Put new headers in your folder (`nn/`, `data/` or `hybrid/`).
2. Add `tests/test_memberN.cpp` and a matching target in `CMakeLists.txt`:
   ```
   add_executable(test_memberN tests/test_memberN.cpp)
   target_link_libraries(test_memberN PRIVATE nn ga)
   ```
3. Log every AI prompt you use in `report/prompts.md`.
