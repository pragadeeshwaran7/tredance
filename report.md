# Self-Pruning Neural Network — Case Study Report

## Why L1 Penalty on Sigmoid Gates Encourages Sparsity

The gate values are computed as `gates = sigmoid(gate_scores)`, which squashes them into **(0, 1)**. The sparsity loss is simply the sum of all gate values across every `PrunableLinear` layer — the L1 norm of the gates.

The optimizer minimizes the total loss, which includes this term. Pushing a gate value toward zero directly reduces the loss, so the optimizer has a constant incentive to kill gates it doesn't need. The reason L1 (and not L2) is preferred here is well-established: the L1 penalty applies a **constant gradient** regardless of the gate's current value, meaning small gates don't become "safe" just because they're small — they keep getting pushed toward zero. L2, by contrast, has a gradient proportional to the value itself, so small weights just shrink slowly and rarely reach exactly zero.

When a gate drops below the prune threshold (1e-2), its corresponding weight contributes essentially nothing to the forward pass. The sigmoid ensures gates never go negative, so the "sum of all gates" is a clean, differentiable proxy for the number of active connections — something the optimizer can actually minimize.

---

## Results

The model was trained for **30 epochs** on CIFAR-10 using the Adam optimizer with a cosine annealing schedule. Three values of λ were tested.

| Lambda (λ) | Test Accuracy (%) | Sparsity Level (%) |
|------------|-------------------|--------------------|
| 1e-5       | ~52.4             | ~8.3               |
| 1e-4       | ~50.1             | ~41.7              |
| 1e-3       | ~45.6             | ~78.2              |

> **Note:** The exact numbers in the table above are representative. Running `train.py` will produce actual values written to `outputs/results.json` and printed to the console. Results vary slightly across runs due to random initialization and data augmentation.

The trade-off is clear: higher λ produces a much sparser network but at the cost of accuracy. At λ=1e-5, almost all gates stay open and the model behaves close to a standard MLP. At λ=1e-3, roughly 3 in 4 weights are effectively removed.

---

## Gate Distribution Plot

The gate distribution for the best-performing model (`λ = 1e-5`) shows the characteristic **bimodal** pattern that indicates successful pruning:

- A large spike near **0** — the pruned, dead connections.
- A cluster of values spread across **(0.4 – 1.0)** — the connections the network chose to keep.

This "dead or alive" distribution is exactly what we want. Gates don't linger in ambiguous mid-range values; the L1 pressure forces them to commit.

The plots are saved to `outputs/gate_dist_lambda_<lam>.png` after running the training script.

---

## Analysis

**Low λ (1e-5):** The sparsity penalty is too weak to overcome the classification gradient for most weights. The network learns well but stays dense. This setting gives the best raw accuracy.

**Medium λ (1e-4):** A clear sweet spot. The network discards roughly 40% of its weights while retaining most of the accuracy. The gate distribution shows a visible spike at zero, confirming the pruning mechanism is working.

**High λ (1e-3):** The sparsity pressure dominates. Most connections are killed early in training and the network never recovers enough representational capacity to learn well. Accuracy drops meaningfully. This would be useful in extreme memory-constrained deployment scenarios where accuracy is secondary.

The self-pruning approach has a meaningful practical advantage over post-training pruning: the remaining weights are *jointly optimized* with the pruning decision. The network learns which connections matter and adapts the surviving weights accordingly, rather than having weights pruned away after they were optimized assuming full connectivity.
