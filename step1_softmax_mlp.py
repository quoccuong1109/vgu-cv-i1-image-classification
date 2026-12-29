import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

SEED, EPOCHS, BATCH = 42, 10, 128
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"

# Data: 50,000 train / 10,000 validation / 10,000 test
tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
full = datasets.FashionMNIST("data", train=True, download=True, transform=tf)
test = datasets.FashionMNIST("data", train=False, download=True, transform=tf)
idx = torch.randperm(len(full), generator=torch.Generator().manual_seed(SEED)).tolist()
train_dl = DataLoader(Subset(full, idx[:50000]), BATCH, shuffle=True)
val_dl = DataLoader(Subset(full, idx[50000:]), 512)
test_dl = DataLoader(test, 512)

class Softmax(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(28 * 28, 10)      # softmax is inside CrossEntropyLoss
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

@torch.no_grad()
def predict(model, dl):
    model.eval()
    ys, ps = [], []
    for x, y in dl:
        ps.append(model(x.to(device)).argmax(1).cpu()); ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()

def train(model):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    best, best_state = 0.0, None
    for ep in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(y)
        acc = accuracy_score(*predict(model, val_dl))
        print(f"  epoch {ep:2d}  loss {total / 50000:.4f}  val acc {acc:.4f}")
        if acc > best:                        # keep the best epoch on validation
            best = acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

for name, cls in [("Softmax", Softmax), ("MLP", MLP)]:
    torch.manual_seed(SEED)
    model = cls().to(device)
    print(name, sum(p.numel() for p in model.parameters()), "parameters")
    train(model)
    y, p = predict(model, test_dl)            # test set is used once, at the end
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro")
    print(f"  TEST acc {accuracy_score(y, p):.4f}  precision {pr:.4f}  recall {rc:.4f}  F1 {f1:.4f}")
    print(confusion_matrix(y, p))
