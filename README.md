# Self-Pruning Neural Network — Tredence Case Study

A feed-forward network that learns to prune its own weights during training using learnable gates and an L1 sparsity penalty. Built on CIFAR-10.

---

## How It Works

Each linear layer is replaced with a `PrunableLinear` layer that holds a second parameter tensor (`gate_scores`) the same shape as the weights. During the forward pass, the scores are passed through a sigmoid to produce gate values in **(0, 1)**, which are multiplied element-wise with the weights before the standard linear operation.

The total training loss is:

```
Total Loss = CrossEntropyLoss + λ × sum(all gate values)
```

The L1 penalty on the gates constantly pushes them toward zero. Gates that the network doesn't need get zeroed out; useful ones are kept open. After training, any gate below `1e-2` is considered pruned.

---

## Setup

Python 3.9+ recommended.

```bash
pip install -r requirements.txt
```

---

## Running

```bash
python train.py
```

This will:
- Download CIFAR-10 to `./data/` automatically
- Run three experiments with λ ∈ {1e-5, 1e-4, 1e-3}, each for 30 epochs
- Print per-epoch accuracy and sparsity to the console
- Save all outputs (plots, results JSON) to `./outputs/`

Training takes roughly **10–15 minutes** on a GPU and **30–45 minutes** on CPU.

---

## Dashboard

An interactive visualization dashboard is included in the `dashboard/` folder.

**To view:** Open `dashboard/index.html` in a web browser after running `train.py`.

Features:
- 📊 KPI cards — Best accuracy, max sparsity, sweet-spot lambda
- 📈 Trade-off chart — Interactive accuracy vs sparsity visualization
- 📋 Results table — Detailed metrics with pruned weight counts
- 🔬 Gate distribution gallery — Histogram plots for each lambda
- 🏗️ Architecture diagram — Visual flow of the self-pruning MLP
- 💡 How-it-works cards — Explanation of the pruning mechanism

---

## Outputs

```
outputs/
  gate_dist_lambda_1e-05.png    # gate value histogram for each λ
  gate_dist_lambda_0.0001.png
  gate_dist_lambda_0.001.png
  tradeoff.png                  # accuracy vs sparsity trade-off curve
  results.json                  # final accuracy and sparsity for each λ
```

---

## Project Structure

```
.
├── train.py          # PrunableLinear, model, training loop, evaluation
├── report.md         # written analysis of results
├── requirements.txt
├── README.md
├── dashboard/
│   ├── index.html    # interactive results dashboard
│   ├── style.css     # dashboard styles
│   └── app.js        # dashboard logic & charts
└── outputs/          # generated after running train.py
    ├── gate_dist_lambda_*.png
    ├── tradeoff.png
    └── results.json
```

---

## Requirements

- torch
- torchvision
- matplotlib
- numpy

See `requirements.txt` for pinned versions.
