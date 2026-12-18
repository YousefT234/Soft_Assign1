# Cairo University
**Faculty of Computing and Artificial Intelligence**  
**Department of Computer Science**  
**Soft Computing (CS464) – Fall 2026**

---

# Project Report: Hybrid Neuro-Genetic System for Fetal Health Classification

**TA:** Eng. Sarah Elnady | **Lab:** S5,6

| Name | ID |
| --- | --- |
| Kerolos Nakhnokh | 20231233 |
| Yousef Tamer | 20230582 |
| Hossam Zeid | 20230589 |
| Yousef Osama | 20230591 |

---
<!-- Page Break -->

## 1. Problem and Application

Cardiotocography (CTG) is a common medical test used during pregnancy to check the fetal heart rate and uterine contractions. Doctors use CTG readings to tell whether a fetus is healthy or at risk. Because reading CTG signals by hand takes time and can vary from one person to another, an automated classifier can help flag risky cases early.

In this project, we built a hybrid soft computing system in C++17 (from scratch, with no external ML libraries) to classify CTG records into three classes:
- **Class 1 – Normal**
- **Class 2 – Suspect**
- **Class 3 – Pathological**

A big challenge in this problem is **class imbalance**: most records are Normal, while Suspect and Pathological cases are much rarer. A plain neural network with hand-guessed settings often gets decent overall accuracy just by guessing Normal most of the time, while missing many Suspect and Pathological cases. That makes this a good problem to show how a Genetic Algorithm (GA) can improve a Neural Network (NN).

---

## 2. Dataset and Preprocessing

We used the **Fetal Health CTG dataset** (`data/datasets/fetal_health.csv`), which comes from UCI / Kaggle.

| Property | Value |
| --- | --- |
| Raw rows | 2,126 |
| Duplicate rows removed | 13 |
| Final valid rows | 2,113 |
| Input features | 21 numeric features (heart rate, accelerations, uterine contractions, decelerations, histogram stats, etc.) |
| Target classes | 3 (`1.0` Normal: 1,646 [77.9%], `2.0` Suspect: 292 [13.8%], `3.0` Pathological: 175 [8.3%]) |

### Preprocessing steps (`data/Dataset.h`)
1. **Cleaning and deduplication:** We check for missing or non-numeric values and drop the 13 exact duplicate rows before splitting. Dropping duplicates stops the same record from showing up in both training and testing.
2. **One-hot encoding:** The 3 class labels (`1.0`, `2.0`, `3.0`) are mapped to one-hot vectors of length 3 so they match the softmax output layer.
3. **Stratified 70 / 15 / 15 split:** Because the dataset is imbalanced, we use a stratified split so every split keeps the same class ratios:
   - **Train:** 1,479 samples (1,152 Normal, 204 Suspect, 123 Pathological)
   - **Validation:** 317 samples (247 Normal, 44 Suspect, 26 Pathological)
   - **Test:** 317 samples (247 Normal, 44 Suspect, 26 Pathological)
4. **Z-score scaling without data leakage:** `TabularScaler` computes each feature's mean and standard deviation on `X_train` only, then scales `X_train`, `X_val`, and `X_test` using those same values.

---

## 3. Why We Chose These Techniques

### Neural Network (Part 1)
A feed-forward neural network (FFNN) works well for tabular medical data because the link between the 21 CTG features and fetal health is non-linear. Building it from scratch in C++ with clean classes (`Matrix`, `IActivation`, `DenseLayer`, `ILoss`, `NeuralNetwork`, `ModelIO`) lets us control the architecture, activations, weight initialization, training loop, and JSON saving/loading directly.

### Genetic Algorithm (Assignment 1 Toolbox)
Picking NN settings by hand (number of hidden layers, neurons per layer, activation functions, learning rate, batch size, epochs, and weight initialization) is slow and mostly guesswork. These choices mix discrete and continuous values, so we cannot tune them with gradient descent. A Genetic Algorithm searches this space automatically by testing candidate networks and evolving better ones across generations. We reused our GA toolbox from Assignment 1 (`ga/`) without rewriting the GA engine.

### Integration Strategy: Auxiliary
We used an **Auxiliary** integration strategy: the GA supports and optimizes the Neural Network. Instead of running as two separate stages on raw data (Sequential), the GA tunes the NN's architecture and hyperparameters using validation performance, and then the best NN is trained and tested on the unseen test set.

We chose **validation Macro-F1** as the GA fitness score instead of raw accuracy. On an imbalanced dataset, Macro-F1 treats all three classes equally, so the GA is rewarded for finding networks that catch Suspect and Pathological cases, not just Normal ones.

---

## 4. System Architecture

### Input-to-Output Flow

![Hybrid Neuro-Genetic System Architecture](img.png)
*System architecture showing the data pipeline, Auxiliary GA loop, and final test evaluation.*

### Main Modules
- `nn/`: `Matrix.h`, `Activations.h` (ReLU, Sigmoid, Tanh, Linear, Softmax), `NetworkConfig.h`, `DenseLayer.h`, `Loss.h` (MSE, Cross-Entropy), `NeuralNetwork.h` (`forward`, `backward`, `fit`, `predict`, `evaluate`, `save`, `load`), `ModelIO.h` (JSON serializer/parser).
- `ga/`: Assignment 1 GA toolbox (`GeneticAlgorithm<T>`, `TournamentSelection`, `MultiPointCrossover`, `UniformFPMutation`, `ElitistGenerationalReplacement`).
- `data/`: `Dataset.h` (CSV loader, stratified split, scaler) and `Metrics.h` (Accuracy, Macro-F1, Weighted-F1, Confusion Matrix, Cross-Entropy, MSE/RMSE/MAE/R2).
- `hybrid/`: `SearchSpace.h` and `NeuroGeneticTuner.h`.
- `main/hybrid_main.cpp`: Runs the full baseline vs. GA-tuned experiment.

### GA Chromosome Encoding (`hybrid/SearchSpace.h`)
Every gene is a floating-point number in `[0.0, 1.0]`. Keeping all genes in `[0.0, 1.0]` lets us reuse `MultiPointCrossover<double>` and `UniformFPMutation<double>(0.0, 1.0)` directly from Assignment 1.

| Gene Index | Parameter | Search Range / Choices |
| --- | --- | --- |
| `0` | Number of hidden layers | `1` to `2` |
| `1` | Learning rate | `0.001` to `0.2` (log10 scale) |
| `2` | Batch size | `{16, 32, 64}` |
| `3` | Epochs | `20` to `60` |
| `4` | Weight initialization | `{"auto", "he", "xavier"}` |
| `5 + 2*h` | Neurons in hidden layer `h` | `8` to `48` |
| `5 + 2*h + 1` | Activation of hidden layer `h` | `{"relu", "tanh", "sigmoid"}` |

Two practical details in `NeuroGeneticTuner`:
- **Fitness caching:** Decoded configs are cached so identical networks from elitism or cloning are not trained twice.
- **Divergence guard:** If a candidate's learning rate causes `inf`/`NaN` loss, `fit()` stops early (`net.diverged = true`) and the tuner assigns a worst-case score so the GA keeps running safely.

---

## 5. Experiments and Results

### Setup
- **Baseline NN:** `21 -> 16 (sigmoid) -> 3 (softmax)`, `xavier` init, `lr = 0.01`, `batch_size = 32`, `epochs = 40`, `cross_entropy` loss (403 parameters).
- **GA Settings:** `pop_size = 10`, `max_generations = 6`, `crossover_rate = 0.8`, `mutation_rate = 0.2`, `elitism_count = 2`, `TournamentSelection(3)`, `MultiPointCrossover(2)`, `UniformFPMutation(0, 1)`, maximizing validation `macro_f1`.

### Best Network Found by the GA
- **Architecture:** `21 -> 17 (tanh) -> 46 (relu) -> 3 (softmax)` (1,343 parameters)
- **Hyperparameters:** `lr = 0.058047`, `epochs = 57`, `batch_size = 16`, `init = xavier`, `loss = cross_entropy`
- **Search stats:** 61 unique evaluations, 9 cache hits; Validation Macro-F1 rose from `0.9153` (Gen 1) to `0.9261` (Gen 6).

### Baseline vs. GA-Tuned Comparison

| Model & Split | Accuracy | Macro-F1 | Weighted-F1 | Cross-Entropy Loss |
| --- | --- | --- | --- | --- |
| Baseline (Validation) | 86.12% | 63.53% | 83.47% | 0.3552 |
| **GA-Tuned (Validation)** | **94.95%** | **92.61%** | **95.06%** | **0.1301** |
| Baseline (Test) | 82.33% | 48.31% | 78.07% | 0.4253 |
| **GA-Tuned (Test)** | **89.59%** | **81.33%** | **89.80%** | **0.2946** |

On the unseen test set, the GA-tuned model improved **Accuracy by +7.26%** and **Macro-F1 by +33.01%**, while cutting cross-entropy loss from `0.4253` down to `0.2946`.

### GA-Tuned Test Confusion Matrix

| Actual \ Predicted | Normal | Suspect | Pathological |
| --- | --- | --- | --- |
| **Normal (247)** | 231 | 14 | 2 |
| **Suspect (44)** | 9 | 35 | 0 |
| **Pathological (26)** | 3 | 5 | 18 |

The baseline struggled badly on minority classes (Test Macro-F1 = 48.31%), whereas the GA-tuned network correctly identified 35/44 Suspect cases and 18/26 Pathological cases while keeping 231/247 Normal cases right.

### Model Saving and Loading Check
The winning model was saved to `best_fetal_health_model.json` with 17-digit precision and loaded back using `NeuralNetwork::load()`. The reloaded model produced the exact same Test Macro-F1 (`0.8133`).

---

## 6. Screenshots

![Figure 1: Dataset loading, stratified split summary, and Baseline NN output](screenshots/img.png)
*Figure 1: Dataset loading, stratified 70/15/15 split summary, and Baseline Neural Network training and evaluation.*

![Figure 2: GA search progress and winning network architecture](screenshots/img_1.png)
*Figure 2: Auxiliary GA hyperparameter search progress (61 unique evaluations, 9 cache hits) and the best network found.*

![Figure 3: Final Baseline vs. GA-Tuned comparison, Confusion Matrix, and JSON save/reload check](screenshots/img_2.png)
*Figure 3: Baseline vs. GA-Tuned comparison on the unseen test set, Confusion Matrix, and JSON save/reload check.*

---

## Appendix A: Initial Design (Before Using AI)

Before writing any code or using AI tools, our team agreed on the overall design below so all four parts would fit together cleanly.

### Problem and Dataset
- Solve **Fetal Health Classification** using the CTG dataset (`fetal_health.csv`, 21 numeric features, 3 classes: Normal, Suspect, Pathological).
- Clean the CSV by dropping missing rows and exact duplicates, then split the data into 70% train, 15% validation, and 15% test using a stratified split so minority classes stay balanced across splits.
- Scale features with Z-score scaling fitted on the training set only to avoid data leakage.

### Hybrid Technique and Integration Strategy
- Build a **Neuro-Genetic** system using an **Auxiliary** strategy: our GA toolbox from Assignment 1 searches for the best NN architecture and hyperparameters, then the best NN is evaluated on the unseen test set.
- Use validation **Macro-F1** as the GA fitness function instead of plain accuracy because the dataset is imbalanced.

### Neural Network Design
- Keep the NN modular and header-only in C++17 (`nn/`), with no external ML libraries:
  - `Matrix`: row-major matrix storage, multiplication, transpose, bias addition, element-wise product, and `apply`.
  - `IActivation`: interface with `Sigmoid`, `ReLU`, `Tanh`, `Linear`, and `Softmax`.
  - `NetworkConfig`: single struct holding layer sizes, activations, weight init, loss, learning rate, epochs, batch size, and random seed, plus `validate()`.
  - `DenseLayer`: weights `W`, biases `b`, He/Xavier/random init, `forward()` caching `X`, `z`, `a`, and `backward()` + `update()`.
  - `ILoss`: `MSELoss` and `CrossEntropyLoss`.
  - `NeuralNetwork`: builds layers from `NetworkConfig`, runs `forward()`, `backward()`, mini-batch `fit()`, `predict()`, `evaluate()`, and JSON `save()`/`load()` via `ModelIO`.

### GA Design
- Reuse `GeneticAlgorithm<double>` from `ga/` (Tournament Selection, Multi-Point Crossover, Uniform FP Mutation, Elitist Generational Replacement).
- Encode every tunable NN setting into a normalized `[0, 1]` floating-point chromosome (`SearchSpace`): number of hidden layers, learning rate (log scale), batch size, epochs, weight init, and per-layer neuron count + activation.
- Cache evaluated configs and stop early if a candidate's training diverges (`inf`/`NaN`).

### Evaluation Plan
- Train a simple hand-picked baseline NN (`21 -> 16 -> 3`, sigmoid, `lr = 0.01`, 40 epochs).
- Run the GA tuner on the training/validation split, then compare Baseline vs. GA-Tuned on the unseen test set using Accuracy, Macro-F1, Weighted-F1, Cross-Entropy Loss, and the Confusion Matrix.
- Save the best model to JSON, load it back, and check that predictions and metrics match.

---

## Appendix B: AI Usage and Prompt Log

We used AI step by step, one small task at a time, rather than pasting the whole project specification at once. After each step we compiled, ran checks, and adjusted anything that did not fit our design.

| Date | Member | Part / File | Prompt (as sent) | What we kept or changed |
| --- | --- | --- | --- | --- |
| 12/16/2026 | Kerolos Nakhnokh | `nn/Matrix.h` | `can u write a simple Matrix class in c++ with multiply, transpose, bias addition, and elementwise multiply?` | Kept the row-major `vector<double>` layout and added shape checks on each operation. |
| 12/16/2026 | Kerolos Nakhnokh | `nn/Activations.h` | `now add an IActivation interface with relu, sigmoid, tanh, linear, and softmax with forward and derivative` | Kept the interface pattern and the row-max subtraction in softmax to stop `exp()` overflow. |
| 12/16/2026 | Kerolos Nakhnokh | `nn/NetworkConfig.h` | `make a NetworkConfig struct to hold layer sizes, activations, loss, lr, epochs, batch size, and a validate function` | Kept all fields in one struct and added a check so softmax is only allowed on the output layer. |
| 12/16/2026 | Kerolos Nakhnokh | `nn/DenseLayer.h`, `nn/NeuralNetwork.h` | `build DenseLayer with he/xavier weight init and forward pass, and connect the layers in NeuralNetwork` | Kept `X`, `z`, and `a` cached inside each layer so backprop can use them later. |
| 12/17/2026 | Hossam Zeid | `nn/Loss.h` | `can u add MSE and cross entropy loss classes with compute and gradient methods?` | Kept `ILoss`, `MSELoss`, and `CrossEntropyLoss` with probability clipping to avoid `log(0)`. |
| 12/17/2026 | Hossam Zeid | `nn/DenseLayer.h`, `nn/NeuralNetwork.h` | `implement backward() for DenseLayer and NeuralNetwork using the saved forward values` | Used the simplified `(p - y) / m` gradient for softmax + cross-entropy and checked gradients with finite differences. |
| 12/17/2026 | Hossam Zeid | `nn/NeuralNetwork.h` | `now add mini-batch fit() to train the network and stop early if the loss becomes nan or inf` | Kept epoch shuffling and added a `diverged` flag so bad GA configs stop safely without crashing. |
| 12/18/2026 | Yousef Osama | `data/Dataset.h` | `write a csv loader in Dataset.h that drops missing and duplicate rows and one-hot encodes the class labels` | Kept CSV quote/BOM handling, duplicate removal, and numeric label sorting for `1.0`, `2.0`, `3.0`. |
| 12/18/2026 | Yousef Osama | `data/Dataset.h` | `add stratified train/val/test split and z-score scaling fitted on train only so there is no data leakage` | Kept 70/15/15 stratified splitting and handled constant features so scaling never divides by zero. |
| 12/18/2026 | Yousef Osama | `data/Metrics.h`, `nn/NeuralNetwork.h` | `add accuracy, macro f1, confusion matrix, and mse in Metrics.h and connect predict() and evaluate() in NeuralNetwork` | Kept `evaluate()` returning a `map<string, double>` so the GA tuner can read `"macro_f1"` directly. |
| 12/18/2026 | Yousef Osama | `nn/ModelIO.h`, `nn/NeuralNetwork.h` | `write a simple json save and load in ModelIO.h without external libraries so we can save and reload trained models` | Kept 17-digit precision so reloaded weights give the exact same predictions and test score. |
| 12/18/2026 | Yousef Tamer | `hybrid/SearchSpace.h` | `create a SearchSpace struct that maps a [0, 1] double chromosome to NetworkConfig with log scale for learning rate` | Kept normalized `[0, 1]` genes so Assignment 1's `MultiPointCrossover` and `UniformFPMutation` work directly. |
| 12/18/2026 | Yousef Tamer | `hybrid/NeuroGeneticTuner.h` | `wrap our assignment 1 GeneticAlgorithm to tune the nn using SearchSpace and cache fitness so we dont retrain the same config` | Added a feasibility guard and divergence check so invalid or diverged networks get a worst-case score. |
| 12/18/2026 | Yousef Tamer | `main/hybrid_main.cpp` | `wire everything in hybrid_main.cpp to load fetal_health.csv, train a baseline nn, run the ga tuner on val macro f1, compare on test, and save the best model` | Adjusted GA population and generations for reasonable runtime and saved the model JSON to the project root. |
