# I1: Image classification

Computer Vision & Perceptive AI, MCS 2026, Vietnamese-German University.
Dataset: Fashion-MNIST, split 50,000 train / 10,000 validation / 10,000 test (seed 42).

## Run

```
pip install -r requirements.txt
python step1_softmax_mlp.py
```

The dataset downloads into `data/` on the first run.

## Progress

- [x] Softmax linear classifier: test accuracy 0.8376, macro F1 0.8384
- [x] MLP: test accuracy 0.8807, macro F1 0.8796
- [ ] CNN
- [ ] Vision Transformer
- [ ] Comparison on the same split

## AI Disclosure Statement

The starter code for the softmax and MLP step was drafted with Claude (Anthropic).
