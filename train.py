import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
import json


class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.gate_scores = nn.Parameter(torch.ones(out_features, in_features))

        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self):
        with torch.no_grad():
            return torch.sigmoid(self.gate_scores)


class SelfPruningNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3072, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = PrunableLinear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.fc3 = PrunableLinear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.fc4 = PrunableLinear(128, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.dropout(x, p=0.3, training=self.training)
        x = F.relu(self.bn2(self.fc2(x)))
        x = F.dropout(x, p=0.3, training=self.training)
        x = F.relu(self.bn3(self.fc3(x)))
        return self.fc4(x)

    def sparsity_loss(self):
        loss = 0.0
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                loss = loss + torch.sigmoid(m.gate_scores).sum()
        return loss

    def get_all_gates(self):
        parts = []
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                parts.append(m.get_gates().flatten())
        return torch.cat(parts)

    def sparsity_percent(self, threshold=1e-2):
        gates = self.get_all_gates()
        return (gates < threshold).float().mean().item() * 100


def get_loaders(batch_size=128):
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2023, 0.1994, 0.2010)

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = datasets.CIFAR10(root="./data", train=True, download=True, transform=train_transform)
    test_set = datasets.CIFAR10(root="./data", train=False, download=True, transform=test_transform)

    use_cuda = torch.cuda.is_available()
    nw = 2 if use_cuda else 0
    pm = use_cuda

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=nw, pin_memory=pm)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=nw, pin_memory=pm)

    return train_loader, test_loader


def train_one_epoch(model, loader, optimizer, criterion, lam, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()

        outputs = model(inputs)
        cls_loss = criterion(outputs, targets)
        sparse_loss = model.sparsity_loss()
        loss = cls_loss + lam * sparse_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        preds = outputs.argmax(dim=1)
        correct += preds.eq(targets).sum().item()
        total += inputs.size(0)

    return total_loss / total, correct / total * 100


def evaluate(model, loader, criterion, lam, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            cls_loss = criterion(outputs, targets)
            sparse_loss = model.sparsity_loss()
            loss = cls_loss + lam * sparse_loss

            total_loss += loss.item() * inputs.size(0)
            preds = outputs.argmax(dim=1)
            correct += preds.eq(targets).sum().item()
            total += inputs.size(0)

    return total_loss / total, correct / total * 100


def run_experiment(lam, epochs, device, seed=42):
    torch.manual_seed(seed)

    train_loader, test_loader = get_loaders()
    model = SelfPruningNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"\n{'='*55}")
    print(f"  Lambda = {lam}   |   Epochs = {epochs}")
    print(f"{'='*55}")

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, lam, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, lam, device)
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            sparsity = model.sparsity_percent()
            print(f"  Epoch {epoch:>3} | Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}% | Sparsity: {sparsity:.1f}%")

    final_sparsity = model.sparsity_percent()
    _, final_acc = evaluate(model, test_loader, criterion, lam, device)

    print(f"\n  Final Test Accuracy : {final_acc:.2f}%")
    print(f"  Final Sparsity      : {final_sparsity:.2f}%")

    return model, final_acc, final_sparsity


def plot_gate_distribution(model, lam, save_path):
    gates = model.get_all_gates().numpy()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(gates, bins=80, color="#4C72B0", edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Gate Value", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Gate Value Distribution  (λ = {lam})", fontsize=13)
    ax.axvline(x=0.01, color="red", linestyle="--", linewidth=1.2, label="Prune threshold (0.01)")
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Plot saved -> {save_path}")


def plot_tradeoff(results, save_path):
    lambdas = [r["lambda"] for r in results]
    accuracies = [r["accuracy"] for r in results]
    sparsities = [r["sparsity"] for r in results]

    fig, ax1 = plt.subplots(figsize=(7, 4))
    color1, color2 = "#2196F3", "#FF5722"

    ax1.set_xlabel("Lambda (λ)", fontsize=12)
    ax1.set_ylabel("Test Accuracy (%)", color=color1, fontsize=12)
    ax1.plot(lambdas, accuracies, "o-", color=color1, linewidth=2, markersize=8, label="Accuracy")
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.set_xscale("log")

    ax2 = ax1.twinx()
    ax2.set_ylabel("Sparsity (%)", color=color2, fontsize=12)
    ax2.plot(lambdas, sparsities, "s--", color=color2, linewidth=2, markersize=8, label="Sparsity")
    ax2.tick_params(axis="y", labelcolor=color2)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=10)

    plt.title("Sparsity vs Accuracy Trade-off", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Trade-off plot saved -> {save_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs("outputs", exist_ok=True)

    lambdas = [1e-5, 1e-4, 1e-3]
    epochs = 30
    results = []
    best_model = None
    best_lam = None

    for lam in lambdas:
        model, acc, sparsity = run_experiment(lam, epochs, device)
        results.append({"lambda": lam, "accuracy": round(acc, 2), "sparsity": round(sparsity, 2)})

        gate_plot_path = f"outputs/gate_dist_lambda_{lam}.png"
        plot_gate_distribution(model, lam, gate_plot_path)

        if best_model is None or (acc > results[0]["accuracy"]):
            best_model = model
            best_lam = lam

    plot_tradeoff(results, "outputs/tradeoff.png")

    with open("outputs/results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n\nSummary")
    print("-" * 45)
    print(f"{'Lambda':<12} {'Test Acc (%)':<16} {'Sparsity (%)'}")
    print("-" * 45)
    for r in results:
        print(f"{r['lambda']:<12} {r['accuracy']:<16} {r['sparsity']}")
    print("-" * 45)
    print("\nAll outputs saved to ./outputs/")


if __name__ == "__main__":
    main()
