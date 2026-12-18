# Member 2 – what I built and how to explain it

## Files
| File | What it does |
| --- | --- |
| `nn/Loss.h` | `ILoss` + `MSELoss` and `CrossEntropyLoss` (categorical or binary) |
| `nn/DenseLayer.h` | `backward`, `backward_from_dz`, `update` |
| `nn/NeuralNetwork.h` | `backward`, `fit`, `compute_loss` |
| `tests/test_member2.cpp` | Losses, a layer by hand, gradient check, XOR, blobs, sin(x), errors (`test_member2`) |

## Backprop through one layer
Forward: `z = X*W + b`, `a = f(z)`. Backward, given `dA`:
- `dZ = dA (.) f'(z)`
- `dW = X^T * dZ`, `db` = column sums of `dZ`
- `dX = dZ * W^T` → becomes `dA` for the previous layer

Then `W -= lr * dW`, `b -= lr * db`.

At the output, softmax + cross-entropy (and sigmoid + binary cross-entropy) simplify to `dZ = (p - y) / m`, so we skip the softmax derivative. MSE uses `dA = 2(p - y) / n` and goes through `f'(z)` normally.

## fit()
Each epoch: shuffle, split into mini-batches, then `forward → loss → backward → update` per batch. Returns the loss per epoch. `batch_size = 1` is SGD, `batch_size >= n` is full-batch.
If the loss becomes inf/nan, it stops and sets `diverged` instead of throwing, so one bad config doesn't crash the GA.

## Likely TA questions
- **Why divide by m?** The loss is an average, so the step size doesn't change with batch size.
- **Why `p - y`?** `dL/dp = -y/p` times the softmax Jacobian `p_j(δ_ij - p_i)` sums to `p_i - y_i`, since one-hot `y` sums to 1.
- **Why shuffle every epoch?** Different batches each epoch, so training doesn't cycle on the same gradient noise.
- **How do you know the gradients are right?** Test 3 compares them with finite differences; the error is around 1e-8.

## Live changes
- **Momentum:** keep `vW`, `vb` in the layer; `vW = beta*vW + dW; W -= lr*vW`.
- **L2:** add `lambda * W` to `dW`.
- **LR decay:** `lr = lr0 / (1 + decay * epoch)` at the start of each epoch.
- **Print loss:** `net.print_every = 10;`
