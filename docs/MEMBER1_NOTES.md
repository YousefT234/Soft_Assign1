# Member 1 – what I built and how to explain it

## Files
| File | What it does |
| --- | --- |
| `nn/Matrix.h` | Small matrix class: `*` (matrix product), `transpose`, `add_row_vector` (bias), `hadamard`, `apply` |
| `nn/Activations.h` | `IActivation` interface + Sigmoid, ReLU, Tanh, Linear, Softmax, each with `forward(z)` and `derivative(z)`; `make_activation("relu")` |
| `nn/NetworkConfig.h` | Every hyperparameter in one struct (like `GAParameters`), with `validate()` |
| `nn/DenseLayer.h` | Weights `W`, bias `b`, weight initialisation, `forward()`; keeps `X`, `z`, `a` for backprop |
| `nn/NeuralNetwork.h` | Builds the layers from the config, `forward()`, `summary()`; empty methods for Members 2 and 3 |
| `tests/test_member1.cpp` | 22 checks for all of the above (CMake target `test_member1`) |
| `ga/` | GA toolbox from Assignment 1, used by Member 4 |

## Forward propagation, one line per layer
`z = X*W + b`, then `a = f(z)`. The output `a` becomes the next layer's input.
Shapes: `X` (samples x n_in), `W` (n_in x n_out), `b` (1 x n_out), `z` and `a` (samples x n_out).
`add_row_vector` adds `b` to every row, one bias per neuron.

## Likely TA questions
- **Why not start all weights at 0?** Every neuron in a layer would get the same gradient and stay identical, so the layer would act like one neuron.
- **Why He vs Xavier?** ReLU zeroes about half its inputs, so He uses a bigger variance (2/n_in) to keep the signal from shrinking layer by layer. Xavier (1/n_in) suits sigmoid and tanh. `auto` picks He for ReLU layers and Xavier otherwise.
- **Why subtract the max in softmax?** `exp(1000)` overflows to infinity. Subtracting the row max gives the same probabilities with no overflow (the test uses [1000, 1001]).
- **Why does softmax's `derivative` throw?** Softmax is always used with cross-entropy, and together their gradient is just `y_pred - y_true`. Member 2 uses that directly.
- **Why keep X, z and a in the layer?** Backprop needs them: `dZ = dA (.) f'(z)`, `dW = X^T * dZ`, `db = column sums of dZ`.
- **Why an interface for activations?** It's the same design as the GA toolbox (`ISelection`, `IMutation`...). A new activation is one new class, and nothing else changes.
- **Why a config struct?** The GA (Member 4) decodes each chromosome into a `NetworkConfig` and builds a network from it in one line.

## Live changes the TA may ask for
- **Add Leaky ReLU:** copy the `ReLU` class, use `x > 0 ? x : 0.01 * x` and derivative `x > 0 ? 1 : 0.01`, then add one line to `make_activation`.
- **Add a hidden layer:** add a size to `layer_sizes` and an activation to `activations`.
- **Change the initialisation:** edit `DenseLayer::init_weights`.
- **Print each layer's output:** add a `cout` inside the loop in `NeuralNetwork::forward`.
