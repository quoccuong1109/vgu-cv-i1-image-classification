# I1: Image classification

Computer Vision & Perceptive AI, MCS 2026, Vietnamese-German University.
Dataset: Fashion-MNIST, split 50,000 train / 10,000 validation / 10,000 test (seed 42).

## Run

```
pip install -r requirements.txt
python run_all.py
```

This trains softmax, MLP, CNN and Vision Transformer on the same split and writes `results/`.
`step1_softmax_mlp.py` is the earlier two-model version.
The dataset downloads into `data/` on the first run.

## Results (test set, 10 epochs, seed 42)

| Model | Parameters | Accuracy | Precision | Recall | F1 | F1 on Shirt | Train time (s) |
|---|---|---|---|---|---|---|---|
| Softmax | 7,850 | 0.8390 | 0.8377 | 0.8390 | 0.8357 | 0.5426 | 52 |
| MLP | 235,146 | 0.8845 | 0.8838 | 0.8845 | 0.8833 | 0.6917 | 60 |
| CNN | 468,202 | 0.9258 | 0.9271 | 0.9258 | 0.9259 | 0.7770 | 666 |
| ViT | 139,018 | 0.8742 | 0.8735 | 0.8742 | 0.8727 | 0.6656 | 627 |

Device: cpu. Epochs: 10. Seed: 42.

Confusion matrices: `results/confusion_*.png`. All metrics: `results/metrics.json`.

## Progress

- [x] Softmax, MLP, CNN, Vision Transformer on the same split
- [x] Accuracy, precision, recall, F1 and confusion matrix per model
- [ ] Results page, PDF report, video

## AI Disclosure Statement

Claude (Anthropic) wrote the softmax and MLP starter script and `run_all.py` (softmax, MLP, CNN, ViT, metrics, confusion matrices), explained the code to me, and helped draft the wording of the result explanations.
I ran the code on my own computer, read it, checked the numbers against `results/metrics.json`, and edited the explanations.
