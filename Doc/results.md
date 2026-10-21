# 🐧 Penguin Classification Results — Perceptron vs Adaline

> **Settings:** Learning Rate = `0.01` | Epochs = `50` | Seed = `42` | Train split = 30 samples per species
> **Bold test accuracy** = ≥ 95%

---

## Overview

All **C(5,2) = 10** feature pairs are tested, each against all 3 binary comparisons, both models, and both bias settings — **120 experiments total**.

| Parameter | Options |
|---|---|
| Features (pick 2 of 5) | CulmenLength, CulmenDepth, FlipperLength, OriginLocation, BodyMass |
| Model | Perceptron · Adaline |
| Comparisons | Adelie vs Chinstrap (1) · Adelie vs Gentoo (2) · Chinstrap vs Gentoo (3) |
| Bias | On (✓) · Off (✗) |

---

## Feature Pair 1 — `CulmenLength` × `CulmenDepth`

### Comparison 1: Adelie vs Chinstrap

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 98.33% | **100.00%** | 0.0167 | 0.00% |
| Perceptron | ✗ | 91.67% | **95.00%** | 0.0833 | 5.00% |
| Adaline | ✓ | 96.67% | **100.00%** | 0.0598 | 0.00% |
| Adaline | ✗ | 75.00% | 67.50% | 0.2635 | 32.50% |

### Comparison 2: Adelie vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 98.33% | **97.50%** | 0.0167 | 2.50% |
| Perceptron | ✗ | 98.33% | **97.50%** | 0.0167 | 2.50% |
| Adaline | ✓ | 98.33% | **100.00%** | 0.0253 | 0.00% |
| Adaline | ✗ | 88.33% | 82.50% | 0.2067 | 17.50% |

### Comparison 3: Chinstrap vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 95.00% | 87.50% | 0.0500 | 12.50% |
| Perceptron | ✗ | 78.33% | 80.00% | 0.2167 | 20.00% |
| Adaline | ✓ | 96.67% | **100.00%** | 0.0481 | 0.00% |
| Adaline | ✗ | 96.67% | **95.00%** | 0.0717 | 5.00% |

#### Average test accuracy

| Model | Bias | Avg Test Acc |
|---|:---:|---:|
| Perceptron | ✓ | 95.00% |
| Perceptron | ✗ | 90.83% |
| Adaline | ✓ | **100.00%** |
| Adaline | ✗ | 81.67% |

---

## Feature Pair 2 — `CulmenLength` × `FlipperLength`

### Comparison 1: Adelie vs Chinstrap

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 90.00% | 92.50% | 0.1000 | 7.50% |
| Perceptron | ✗ | 93.33% | **100.00%** | 0.0667 | 0.00% |
| Adaline | ✓ | 93.33% | 92.50% | 0.0727 | 7.50% |
| Adaline | ✗ | 76.67% | 72.50% | 0.2290 | 27.50% |

### Comparison 2: Adelie vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 98.33% | **100.00%** | 0.0167 | 0.00% |
| Perceptron | ✗ | 98.33% | **100.00%** | 0.0167 | 0.00% |
| Adaline | ✓ | 98.33% | **100.00%** | 0.0442 | 0.00% |
| Adaline | ✗ | 95.00% | 87.50% | 0.1548 | 12.50% |

### Comparison 3: Chinstrap vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 95.00% | **97.50%** | 0.0500 | 2.50% |
| Perceptron | ✗ | 96.67% | **97.50%** | 0.0333 | 2.50% |
| Adaline | ✓ | 95.00% | **97.50%** | 0.0584 | 2.50% |
| Adaline | ✗ | 85.00% | 90.00% | 0.1627 | 10.00% |

#### Average test accuracy

| Model | Bias | Avg Test Acc |
|---|:---:|---:|
| Perceptron | ✓ | 96.67% |
| Perceptron | ✗ | **99.17%** |
| Adaline | ✓ | 96.67% |
| Adaline | ✗ | 83.33% |

---

## Feature Pair 3 — `CulmenLength` × `OriginLocation`

### Comparison 1: Adelie vs Chinstrap

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 95.00% | **95.00%** | 0.0500 | 5.00% |
| Perceptron | ✗ | 96.67% | **95.00%** | 0.0333 | 5.00% |
| Adaline | ✓ | 98.33% | **95.00%** | 0.0584 | 5.00% |
| Adaline | ✗ | 80.00% | 70.00% | 0.3321 | 30.00% |

### Comparison 2: Adelie vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 85.00% | 92.50% | 0.1500 | 7.50% |
| Perceptron | ✗ | 78.33% | 80.00% | 0.2167 | 20.00% |
| Adaline | ✓ | 91.67% | **95.00%** | 0.0963 | 5.00% |
| Adaline | ✗ | 50.00% | 50.00% | 0.4059 | 50.00% |

### Comparison 3: Chinstrap vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 100.00% | **100.00%** | 0.0000 | 0.00% |
| Perceptron | ✗ | 100.00% | **100.00%** | 0.0000 | 0.00% |
| Adaline | ✓ | 100.00% | **100.00%** | 0.0000 | 0.00% |
| Adaline | ✗ | 70.00% | 75.00% | 0.2622 | 25.00% |

#### Average test accuracy

| Model | Bias | Avg Test Acc |
|---|:---:|---:|
| Perceptron | ✓ | 95.83% |
| Perceptron | ✗ | 91.67% |
| Adaline | ✓ | **96.67%** |
| Adaline | ✗ | 65.00% |

---

## Feature Pair 4 — `CulmenLength` × `BodyMass`

### Comparison 1: Adelie vs Chinstrap

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 93.33% | 92.50% | 0.0667 | 7.50% |
| Perceptron | ✗ | 96.67% | **95.00%** | 0.0333 | 5.00% |
| Adaline | ✓ | 96.67% | **97.50%** | 0.0487 | 2.50% |
| Adaline | ✗ | 76.67% | 72.50% | 0.2474 | 27.50% |

### Comparison 2: Adelie vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 98.33% | **100.00%** | 0.0167 | 0.00% |
| Perceptron | ✗ | 98.33% | **100.00%** | 0.0167 | 0.00% |
| Adaline | ✓ | 98.33% | **100.00%** | 0.0394 | 0.00% |
| Adaline | ✗ | 95.00% | 90.00% | 0.1461 | 10.00% |

### Comparison 3: Chinstrap vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 95.00% | **97.50%** | 0.0500 | 2.50% |
| Perceptron | ✗ | 96.67% | **97.50%** | 0.0333 | 2.50% |
| Adaline | ✓ | 96.67% | **97.50%** | 0.0584 | 2.50% |
| Adaline | ✗ | 85.00% | 90.00% | 0.1627 | 10.00% |

#### Average test accuracy

| Model | Bias | Avg Test Acc |
|---|:---:|---:|
| Perceptron | ✓ | 96.67% |
| Perceptron | ✗ | **97.50%** |
| Adaline | ✓ | **98.33%** |
| Adaline | ✗ | 84.17% |

---

## Feature Pair 5 — `CulmenDepth` × `FlipperLength`

### Comparison 1: Adelie vs Chinstrap

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 53.33% | 60.00% | 0.4667 | 40.00% |
| Perceptron | ✗ | 55.00% | 42.50% | 0.4500 | 57.50% |
| Adaline | ✓ | 73.33% | 80.00% | 0.1772 | 20.00% |
| Adaline | ✗ | 45.00% | 35.00% | 0.3619 | 65.00% |

### Comparison 2: Adelie vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 98.33% | **100.00%** | 0.0167 | 0.00% |
| Perceptron | ✗ | 98.33% | **97.50%** | 0.0167 | 2.50% |
| Adaline | ✓ | 98.33% | **100.00%** | 0.0199 | 0.00% |
| Adaline | ✗ | 98.33% | **97.50%** | 0.1754 | 2.50% |

### Comparison 3: Chinstrap vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 98.33% | 90.00% | 0.0167 | 10.00% |
| Perceptron | ✗ | 98.33% | **97.50%** | 0.0167 | 2.50% |
| Adaline | ✓ | 98.33% | **100.00%** | 0.0228 | 0.00% |
| Adaline | ✗ | 98.33% | **100.00%** | 0.0966 | 0.00% |

#### Average test accuracy

| Model | Bias | Avg Test Acc |
|---|:---:|---:|
| Perceptron | ✓ | 83.33% |
| Perceptron | ✗ | 79.17% |
| Adaline | ✓ | **93.33%** |
| Adaline | ✗ | 77.50% |

---

## Feature Pair 6 — `CulmenDepth` × `OriginLocation`

### Comparison 1: Adelie vs Chinstrap

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 78.33% | 82.50% | 0.2167 | 17.50% |
| Perceptron | ✗ | 78.33% | 82.50% | 0.2167 | 17.50% |
| Adaline | ✓ | 78.33% | 82.50% | 0.1580 | 17.50% |
| Adaline | ✗ | 70.00% | 57.50% | 0.2031 | 42.50% |

### Comparison 2: Adelie vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 91.67% | 92.50% | 0.0833 | 7.50% |
| Perceptron | ✗ | 83.33% | 85.00% | 0.1667 | 15.00% |
| Adaline | ✓ | 96.67% | **95.00%** | 0.0628 | 5.00% |
| Adaline | ✗ | 91.67% | 85.00% | 0.1459 | 15.00% |

### Comparison 3: Chinstrap vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 100.00% | **100.00%** | 0.0000 | 0.00% |
| Perceptron | ✗ | 100.00% | **100.00%** | 0.0000 | 0.00% |
| Adaline | ✓ | 100.00% | **100.00%** | 0.0007 | 0.00% |
| Adaline | ✗ | 88.33% | 82.50% | 0.1803 | 17.50% |

#### Average test accuracy

| Model | Bias | Avg Test Acc |
|---|:---:|---:|
| Perceptron | ✓ | 91.67% |
| Perceptron | ✗ | 89.17% |
| Adaline | ✓ | **92.50%** |
| Adaline | ✗ | 75.00% |

---

## Feature Pair 7 — `CulmenDepth` × `BodyMass`

### Comparison 1: Adelie vs Chinstrap

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 50.00% | 50.00% | 0.5000 | 50.00% |
| Perceptron | ✗ | 50.00% | 47.50% | 0.5000 | 52.50% |
| Adaline | ✓ | 50.00% | 50.00% | 0.2589 | 50.00% |
| Adaline | ✗ | 46.67% | 35.00% | 0.3188 | 65.00% |

### Comparison 2: Adelie vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 96.67% | **100.00%** | 0.0333 | 0.00% |
| Perceptron | ✗ | 98.33% | **100.00%** | 0.0167 | 0.00% |
| Adaline | ✓ | 98.33% | **100.00%** | 0.0258 | 0.00% |
| Adaline | ✗ | 98.33% | **97.50%** | 0.1520 | 2.50% |

### Comparison 3: Chinstrap vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 96.67% | **100.00%** | 0.0333 | 0.00% |
| Perceptron | ✗ | 98.33% | **100.00%** | 0.0167 | 0.00% |
| Adaline | ✓ | 98.33% | **100.00%** | 0.0250 | 0.00% |
| Adaline | ✗ | 98.33% | **97.50%** | 0.1317 | 2.50% |

#### Average test accuracy

| Model | Bias | Avg Test Acc |
|---|:---:|---:|
| Perceptron | ✓ | 83.33% |
| Perceptron | ✗ | 82.50% |
| Adaline | ✓ | **83.33%** |
| Adaline | ✗ | 76.67% |

---

## Feature Pair 8 — `FlipperLength` × `OriginLocation`

### Comparison 1: Adelie vs Chinstrap

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 78.33% | 82.50% | 0.2167 | 17.50% |
| Perceptron | ✗ | 78.33% | 82.50% | 0.2167 | 17.50% |
| Adaline | ✓ | 81.67% | 82.50% | 0.1188 | 17.50% |
| Adaline | ✗ | 48.33% | 55.00% | 0.3272 | 45.00% |

### Comparison 2: Adelie vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 100.00% | **95.00%** | 0.0000 | 5.00% |
| Perceptron | ✗ | 98.33% | **100.00%** | 0.0167 | 0.00% |
| Adaline | ✓ | 98.33% | **100.00%** | 0.0421 | 0.00% |
| Adaline | ✗ | 86.67% | 90.00% | 0.2160 | 10.00% |

### Comparison 3: Chinstrap vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 100.00% | **100.00%** | 0.0000 | 0.00% |
| Perceptron | ✗ | 100.00% | **100.00%** | 0.0000 | 0.00% |
| Adaline | ✓ | 100.00% | **100.00%** | 0.0005 | 0.00% |
| Adaline | ✗ | 88.33% | 90.00% | 0.1643 | 10.00% |

#### Average test accuracy

| Model | Bias | Avg Test Acc |
|---|:---:|---:|
| Perceptron | ✓ | 92.50% |
| Perceptron | ✗ | **94.17%** |
| Adaline | ✓ | **94.17%** |
| Adaline | ✗ | 78.33% |

---

## Feature Pair 9 — `FlipperLength` × `BodyMass`

### Comparison 1: Adelie vs Chinstrap

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 51.67% | 50.00% | 0.4833 | 50.00% |
| Perceptron | ✗ | 48.33% | 55.00% | 0.5167 | 45.00% |
| Adaline | ✓ | 70.00% | 75.00% | 0.1907 | 25.00% |
| Adaline | ✗ | 46.67% | 47.50% | 0.3888 | 52.50% |

### Comparison 2: Adelie vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 96.67% | 92.50% | 0.0333 | 7.50% |
| Perceptron | ✗ | 98.33% | **100.00%** | 0.0167 | 0.00% |
| Adaline | ✓ | 98.33% | **100.00%** | 0.0435 | 0.00% |
| Adaline | ✗ | 83.33% | 80.00% | 0.2316 | 20.00% |

### Comparison 3: Chinstrap vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 93.33% | **95.00%** | 0.0667 | 5.00% |
| Perceptron | ✗ | 88.33% | **95.00%** | 0.1167 | 5.00% |
| Adaline | ✓ | 93.33% | **97.50%** | 0.0812 | 2.50% |
| Adaline | ✗ | 86.67% | 90.00% | 0.1657 | 10.00% |

#### Average test accuracy

| Model | Bias | Avg Test Acc |
|---|:---:|---:|
| Perceptron | ✓ | 79.17% |
| Perceptron | ✗ | 83.33% |
| Adaline | ✓ | **90.83%** |
| Adaline | ✗ | 72.50% |

---

## Feature Pair 10 — `OriginLocation` × `BodyMass`

### Comparison 1: Adelie vs Chinstrap

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 78.33% | 80.00% | 0.2167 | 20.00% |
| Perceptron | ✗ | 78.33% | 82.50% | 0.2167 | 17.50% |
| Adaline | ✓ | 78.33% | 82.50% | 0.1608 | 17.50% |
| Adaline | ✗ | 66.67% | 82.50% | 0.2824 | 17.50% |

### Comparison 2: Adelie vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 86.67% | 92.50% | 0.1333 | 7.50% |
| Perceptron | ✗ | 86.67% | **95.00%** | 0.1333 | 5.00% |
| Adaline | ✓ | 90.00% | 90.00% | 0.0847 | 10.00% |
| Adaline | ✗ | 80.00% | 75.00% | 0.2214 | 25.00% |

### Comparison 3: Chinstrap vs Gentoo

| Model | Bias | Train Acc | Test Acc | Final MSE | Err Rate |
|---|:---:|---:|---:|---:|---:|
| Perceptron | ✓ | 100.00% | **100.00%** | 0.0000 | 0.00% |
| Perceptron | ✗ | 100.00% | **100.00%** | 0.0000 | 0.00% |
| Adaline | ✓ | 100.00% | **100.00%** | 0.0002 | 0.00% |
| Adaline | ✗ | 81.67% | 77.50% | 0.2263 | 22.50% |

#### Average test accuracy

| Model | Bias | Avg Test Acc |
|---|:---:|---:|
| Perceptron | ✓ | 90.83% |
| Perceptron | ✗ | **92.50%** |
| Adaline | ✓ | **90.83%** |
| Adaline | ✗ | 78.33% |

---

## Overall Rankings — Best Feature Pair per Comparison

| Rank | Feature Pair | Best Avg Test Acc (Adaline + Bias) |
|:---:|---|---:|
| 🥇 1 | CulmenLength × CulmenDepth | **100.00%** |
| 🥈 2 | CulmenLength × BodyMass | 98.33% |
| 🥉 3 | CulmenLength × FlipperLength | 96.67% |
| 4 | CulmenLength × OriginLocation | 96.67% |
| 5 | CulmenDepth × OriginLocation | 92.50% |
| 6 | FlipperLength × OriginLocation | 94.17% |
| 7 | CulmenDepth × FlipperLength | 93.33% |
| 8 | FlipperLength × BodyMass | 90.83% |
| 9 | OriginLocation × BodyMass | 90.83% |
| 10 | CulmenDepth × BodyMass | 83.33% |

## Overall Rankings — Worst Feature Pair per Comparison

The hardest comparison across all pairs is **Adelie vs Chinstrap** using **CulmenDepth × BodyMass** — all models fail (≤50% = random).

## Key Takeaways

1. **`CulmenLength` is the single most informative feature** — every pair that includes it scores ≥ 96% average with Adaline + bias.
2. **Adaline + Bias is almost always the best configuration** — averaged across all pairs, removing bias cuts Adaline accuracy by ~15–20 pp.
3. **Perceptron can beat Adaline without bias** in specific cases (e.g., CulmenLength × FlipperLength: 99.17% vs 83.33%) due to threshold-based decisions aligning naturally with the data geometry.
4. **Adelie vs Chinstrap is the hardest comparison** — requires CulmenLength in the feature pair to separate reliably; body-size features alone cannot distinguish them.
5. **Chinstrap vs Gentoo is the easiest** — OriginLocation alone (with any other feature) perfectly separates them (100% test acc), suggesting strong geographic separation.
