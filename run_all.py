"""I1: train four classifiers on Fashion-MNIST with the same split and compare them.

python run_all.py              all four models
python run_all.py --epochs 1   quick check that everything runs
"""
import argparse, json, os, random, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

SEED, BATCH = 42, 128
CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]
device = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- Models ----------
class Softmax(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(28 * 28, 10)          # softmax is inside CrossEntropyLoss

    def forward(self, x):
        return self.fc(x.flatten(1))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 10))

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(cin, cout):                     # two 3x3 convolutions, then halve the size
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                nn.MaxPool2d(2))
        self.features = nn.Sequential(block(1, 32), block(32, 64))   # 28 -> 14 -> 7
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 10))

    def forward(self, x):
        return self.head(self.features(x))


class SelfAttention(nn.Module):
    """Multi-head self-attention written out by hand."""
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.d = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, self.d).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-2, -1) / self.d ** 0.5).softmax(dim=-1)   # (B, heads, N, N)
        return self.out((att @ v).transpose(1, 2).reshape(B, N, C))


class EncoderBlock(nn.Module):
    def __init__(self, dim, heads, drop=0.1):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.att = SelfAttention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(2 * dim, dim), nn.Dropout(drop))

    def forward(self, x):
        x = x + self.att(self.n1(x))              # residual connections, norm first
        return x + self.mlp(self.n2(x))


class ViT(nn.Module):
    def __init__(self, patch=4, dim=64, depth=4, heads=4):
        super().__init__()
        self.patch = patch
        n = (28 // patch) ** 2                    # 49 patches of 4x4 pixels
        self.embed = nn.Linear(patch * patch, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, n + 1, dim))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.Sequential(*[EncoderBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 10)

    def forward(self, x):
        p = self.patch
        x = x.unfold(2, p, p).unfold(3, p, p)     # (B, 1, 7, 7, p, p)
        x = x.reshape(x.size(0), -1, p * p)       # (B, 49, 16)
        x = self.embed(x)
        x = torch.cat([self.cls.expand(x.size(0), -1, -1), x], dim=1) + self.pos
        return self.head(self.norm(self.blocks(x))[:, 0])    # read the class token


# ---------- Training and evaluation (same for every model) ----------
@torch.no_grad()
def predict(model, dl):
    model.eval()
    ys, ps = [], []
    for x, y in dl:
        ps.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def train(model, train_dl, val_dl, epochs):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    best, best_state, history = 0.0, None, []
    for ep in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            seen += len(y)
        acc = accuracy_score(*predict(model, val_dl))
        history.append({"epoch": ep, "loss": total / seen, "val_acc": acc})
        print(f"  epoch {ep:2d}  loss {total / seen:.4f}  val acc {acc:.4f}", flush=True)
        if acc > best:                            # keep the best epoch on validation
            best = acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return history


def save_confusion(cm, name):
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix: {name}")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(f"results/confusion_{name.lower()}.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    args = ap.parse_args()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    os.makedirs("results", exist_ok=True)

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    full = datasets.FashionMNIST("data", train=True, download=True, transform=tf)
    test = datasets.FashionMNIST("data", train=False, download=True, transform=tf)
    idx = torch.randperm(len(full), generator=torch.Generator().manual_seed(SEED)).tolist()
    val_dl = DataLoader(Subset(full, idx[50000:]), 512)
    test_dl = DataLoader(test, 512)

    report = {}
    for name, cls in [("Softmax", Softmax), ("MLP", MLP), ("CNN", CNN), ("ViT", ViT)]:
        torch.manual_seed(SEED)                   # same seed and same batch order for all
        model = cls().to(device)
        train_dl = DataLoader(Subset(full, idx[:50000]), BATCH, shuffle=True,
                              generator=torch.Generator().manual_seed(SEED))
        params = sum(p.numel() for p in model.parameters())
        print(f"{name}: {params} parameters", flush=True)
        t0 = time.time()
        history = train(model, train_dl, val_dl, args.epochs)
        seconds = time.time() - t0
        y, p = predict(model, test_dl)            # test set is used once, at the end
        pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
        _, _, per_class, _ = precision_recall_fscore_support(y, p, average=None, zero_division=0)
        cm = confusion_matrix(y, p)
        save_confusion(cm, name)
        report[name] = {"parameters": params, "train_seconds": round(seconds, 1),
                        "accuracy": accuracy_score(y, p), "precision": pr, "recall": rc, "f1": f1,
                        "f1_per_class": dict(zip(CLASSES, per_class.round(4).tolist())),
                        "confusion_matrix": cm.tolist(), "history": history}
        print(f"  TEST acc {report[name]['accuracy']:.4f}  precision {pr:.4f}  "
              f"recall {rc:.4f}  F1 {f1:.4f}  time {seconds:.0f}s", flush=True)

    lines = ["| Model | Parameters | Accuracy | Precision | Recall | F1 | F1 on Shirt | Train time (s) |",
             "|---|---|---|---|---|---|---|---|"]
    for n, r in report.items():
        lines.append(f"| {n} | {r['parameters']:,} | {r['accuracy']:.4f} | {r['precision']:.4f} | "
                     f"{r['recall']:.4f} | {r['f1']:.4f} | {r['f1_per_class']['Shirt']:.4f} | "
                     f"{r['train_seconds']:.0f} |")
    table = "\n".join(lines)
    print("\n" + table)
    with open("results/summary.md", "w", encoding="utf-8") as f:
        f.write(table + f"\n\nDevice: {device}. Epochs: {args.epochs}. Seed: {SEED}.\n")
    with open("results/metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
