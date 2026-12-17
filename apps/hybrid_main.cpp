// Entry point of the hybrid neuro-genetic system (the project).
// For now it builds a network and runs a forward pass. The steps below get
// filled in as each member finishes their part:
//   1. load and split the dataset          (Member 3, data/)
//   2. train a baseline NN, evaluate it     (Member 2 fit, Member 3 evaluate)
//   3. run the GA to tune the NN            (Member 4, hybrid/)
//   4. compare baseline vs GA-tuned, save the best model (Members 3 + 4)
#include <bits/stdc++.h>
#include "NeuralNetwork.h"
using namespace std;

int main() {
    NetworkConfig cfg;
    cfg.layer_sizes = {4, 8, 3};
    cfg.activations = {"relu", "softmax"};

    NeuralNetwork net(cfg);
    net.summary();

    Matrix X({{5.1, 3.5, 1.4, 0.2}, {6.7, 3.0, 5.2, 2.3}});
    cout << "\nForward pass on 2 samples:\n";
    net.forward(X).print();
    return 0;
}
