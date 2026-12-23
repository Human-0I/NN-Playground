# Project discussion guide

**Project:** classify 256×256 overhead photos into 11 scene classes, using six CNNs trained from scratch.
**Notebook:** `v9.ipynb`

## What the doctor asked for

1. Each person explains **their own model**.
2. During the explanation, you may be asked about the **loss function, activation function and optimizer**.
3. The weights of every trained model must be **saved**.
4. A **test script** must load the best model, classify about 10 new photos from a flash drive, and write a CSV like the Kaggle one.

## Who explains what

Everyone has one model and one shared part. Points are complexity × importance to the neural network, each scored 1–5.

| Person | Model | Shared part | Points |
| --- | --- | --- | ---: |
| 1 | **LocalCNN** | Data, augmentation and prediction | 39 |
| 2 | **SkipCNN** (best single model) | RGB encoder and complete model | 40 |
| 3 | **BranchCNN** | Full training process (`fit`) | 39 |
| 4 | **GateCNN** | One training step and checkpoints | 42 |
| 5 | **DetailCNN** | Hand-made features and test inference | 35 |
| 6 | **DeepCNN** | Results, ensemble and conclusion | 38 |

Present in this order. Each person's code is included in their section, copied from `v9.ipynb`. In the notebook, find it by the function names, not the `[n]` run numbers. Person 5 has the lowest score, so they are a good choice to run the test script.

---

## Everyone must know this

### Loss, optimizer and activation

| Question | Answer |
| --- | --- |
| **Loss function?** | Cross-entropy with label smoothing 0.035, the same for all six models |
| **Why this loss?** | It is the standard choice when each image has exactly one of several classes |
| **Why label smoothing?** | It stops the model from becoming too confident |
| **Optimizer?** | AdamW with weight decay 0.015, the same for all six models |
| **Why AdamW?** | It adapts the step size for each weight, and weight decay helps reduce overfitting |
| **Learning rate?** | OneCycleLR: warms up to 0.002, then decreases |
| **Main activation?** | SiLU, `x × sigmoid(x)`. It is smooth and lets small negative values through |
| **Output activation?** | Softmax, to turn 11 scores into probabilities. Cross-entropy applies it internally during training, so the model itself returns raw scores |

**Activations differ by model, so learn your own row:**

| Model | SiLU | ReLU | Sigmoid |
| --- | :---: | :---: | :---: |
| LocalCNN | ✓ | | |
| SkipCNN | ✓ | ✓ end of residual blocks | |
| BranchCNN | ✓ | | |
| GateCNN | ✓ | ✓ residual blocks in its encoder | ✓ channel gate |
| DetailCNN | ✓ | ✓ end of residual blocks | ✓ channel gate |
| DeepCNN | ✓ | ✓ end of residual blocks | |

### Training settings

| Setting | Value |
| --- | --- |
| Images | 9,180 training, 2,296 validation, 1,100 test |
| Epochs and batch size | 45 epochs, batch size 16 |
| Regularization | Dropout 0.2, weight decay, label smoothing, augmentation |
| Weights kept | The epoch with the lowest validation loss |
| Pretrained weights | None. Every model starts from random weights |

### Results

| Model | Parameters | Conv layers | Best epoch | 1 view | 8 views |
| --- | ---: | ---: | ---: | ---: | ---: |
| LocalCNN | 2,413,931 | 14 | 43 | 96.69% | 97.26% |
| SkipCNN | 5,560,619 | 28 | 39 | 97.26% | **97.47%** |
| BranchCNN | 2,338,411 | 15 | 45 | 96.39% | 96.60% |
| GateCNN | 2,633,843 | 31 | 40 | 97.04% | 97.26% |
| DetailCNN | 4,375,211 | 20 | 43 | 96.95% | 97.26% |
| DeepCNN | 8,217,387 | 34 | 43 | 97.17% | 97.26% |
| **Ensemble of 4** | | | | | **98.30%** |

"8 views" means averaging the prediction over 4 rotations, each with and without a flip. All of these are **validation** scores, not test scores.

### How every model is built

```text
Photo 3×256×256 → RGB encoder → 224×8×8 → model's own layers → average pooling → dropout → linear → 11 scores
```

LocalCNN, SkipCNN and DeepCNN use only the photo. BranchCNN, GateCNN and DetailCNN also receive hand-made measurements.

---

## Person 1: LocalCNN + data and prediction

### Your model
**Idea:** a plain stack of convolutions. It is the simple baseline for the other models.

```text
224×8×8 → conv 1×1 (128) → conv 3×3 (128) → max pooling (4×4)
        → conv 3×3 (256) → conv 3×3 (256) → classifier → 11
```

- **Input:** photo only.
- **Activation:** SiLU.
- **Loss and optimizer:** cross-entropy and AdamW.
- **Result:** 97.26% with 8 views. It starts at 50.83% after epoch 1.
- **Strength:** simple and small. **Weakness:** no shortcuts or attention.

### Your shared part
**Code:** settings, data split, `read_rgb`, `Scenes`, `normalize`, `loader`, `orient`, `forward_view`, `predict`, `evaluate`

- The split is 80/20 and stratified, so both parts have the same class proportions.
- Augmentation: random rotation or flip and color jitter. Photo-only models also get random crops.
- `predict` applies softmax and averages the views.

### Your code

**Your model: `conv`, `classifier`, `LocalCNN`** (notebook section 3)

`conv` and `classifier` are the building blocks that every model uses.

```python
def conv(inputs, outputs, kernel=3, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(outputs),
        nn.SiLU(),
    )


def classifier(channels):
    return nn.Sequential(
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(channels, len(classes))
    )


class LocalCNN(nn.Sequential):
    def __init__(self, inputs, width):
        super().__init__(
            conv(inputs, width, 1),
            conv(width, width),
            nn.MaxPool2d(2),
            conv(width, 2 * width),
            conv(2 * width, 2 * width),
            classifier(2 * width),
        )
```

**Settings** (notebook section 1)

Imports, paths, batch size, epochs and seed.

```python
import gc
import hashlib
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

PROJECT = Path.cwd()
ROOT = PROJECT / "data" / "Data"
if not (ROOT / "labels.csv").exists():
    ROOT = PROJECT / "data"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODE = "rgb_tiles" if DEVICE == "cuda" else "tiles"
assert MODE in ("tiles", "rgb_tiles")
RGB = MODE == "rgb_tiles"
BATCH = 16 if RGB else 128
EPOCHS = 45 if RGB else 32
FINAL_EPOCHS = 6  # Low learning rate, all labeled images
USE_ALL_LABELS = False
WORKERS = 2 if RGB else 0
SEED = 42
WORK = PROJECT / "work" / "v9"
WORK.mkdir(parents=True, exist_ok=True)

cv2.setNumThreads(1)
torch.set_num_threads(5)
print("Device", DEVICE, "| Input", MODE, "| Images in", ROOT)
```

**Data checks and split** (notebook section 1)

Loads the CSV files, checks them, then makes the stratified 80/20 split.

```python
classes = sorted(
    [
        "baseball_field",
        "beach",
        "dense_residential",
        "medium_residential",
        "sparse_residential",
        "forest",
        "parking_lot",
        "river",
        "storage_tanks",
        "harbor",
        "farmland",
    ]
)
labels = pd.read_csv(ROOT / "labels.csv", dtype=str)
test = pd.read_csv(ROOT / "test.csv", dtype=str)
sample = pd.read_csv(ROOT / "sample_submission.csv", dtype=str)
assert set(labels.label) == set(classes) and labels.label.notna().all()
assert not set(labels.image_id).intersection(test.image_id)
assert sorted(sample.image_id) == sorted(test.image_id)


def image_paths(frame, folder):
    assert frame.image_id.is_unique and frame.image_id.notna().all()
    paths = [ROOT / folder / f"{name}.jpg" for name in frame.image_id]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(missing[0])
    return paths


paths = image_paths(labels, "data") + image_paths(test, "test")
y = np.array([classes.index(label) for label in labels.label])
all_ids = np.arange(len(labels))
test_ids = np.arange(len(labels), len(paths))
train_ids, val_ids = train_test_split(all_ids, test_size=0.2, random_state=SEED, stratify=y)
print(len(train_ids), "train |", len(val_ids), "validation |", len(test_ids), "test")
print(labels.label.value_counts())
```

**Read and show photos** (notebook section 2)

Reads one photo as RGB and shows one example of each class.

```python
def read_rgb(path):
    bgr = cv2.imread(str(path))
    if bgr is None or bgr.shape != (256, 256, 3):
        raise ValueError(f"Expected a readable 256 x 256 color image at {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# One example of each class from the training split.
fig, axes = plt.subplots(3, 4, figsize=(11, 8))
for ax in axes.flat:
    ax.axis("off")
for label, ax in enumerate(list(axes.flat)[: len(classes)]):
    index = train_ids[y[train_ids] == label][0]
    ax.imshow(read_rgb(paths[index]))
    ax.set_title(classes[label].replace("_", " "))
plt.tight_layout()
plt.show()
```

**Data pipeline and augmentation** (notebook section 4)

Loads photos, normalizes the measurements, and rotates or flips the inputs.

```python
class Scenes(Dataset):
    def __init__(self, ids, maps, training, crop):
        self.ids = ids
        self.maps = maps
        self.augment = None
        if RGB and training:
            transforms = []
            if crop:
                transforms.append(T.RandomResizedCrop(256, scale=(0.78, 1), ratio=(0.95, 1.05)))
            transforms.append(T.ColorJitter(0.15, 0.15, 0.15))
            self.augment = T.Compose(transforms)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        i = self.ids[index]
        pixels = torch.empty(0)
        if RGB:
            pixels = torch.from_numpy(read_rgb(paths[i])).permute(2, 0, 1)
            if self.augment is not None:
                pixels = self.augment(pixels)
            pixels = (pixels.float() / 255 - 0.45) / 0.25
        target = y[i] if i < len(y) else -1
        return self.maps[i], pixels, target


def normalize(fit_ids, values=features):
    raw = torch.from_numpy(values).permute(0, 3, 1, 2)
    std, mean = torch.std_mean(raw[fit_ids], dim=(0, 2, 3), keepdim=True)
    return ((raw - mean) / std.clamp_min(1e-5)).clamp(-6, 6)


def loader(ids, maps, training=False, crop=False):
    return DataLoader(
        Scenes(ids, maps, training, crop),
        batch_size=BATCH,
        shuffle=training,
        num_workers=WORKERS,
        pin_memory=DEVICE == "cuda",
        persistent_workers=WORKERS > 0,
    )


def orient(x, view):
    if view >= 4:
        x = x.flip(-1)
    return torch.rot90(x, view % 4, dims=(-2, -1))


def forward_view(model, maps, pixels, view):
    tiles = orient(maps, view)
    image = orient(pixels, view) if RGB else None
    with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
        return model(tiles, image).float()
```

**Prediction and evaluation** (notebook section 5)

Softmax probabilities averaged over the views, then validation loss and accuracy.

```python
@torch.inference_mode()
def predict(model, batches, views=1):
    model.eval()
    result = []
    for maps, pixels, _ in batches:
        maps, pixels = maps.to(DEVICE), pixels.to(DEVICE)
        probabilities = []
        for view in range(views):
            logits = forward_view(model, maps, pixels, view)
            probabilities.append(logits.softmax(dim=1))
        result.append(torch.stack(probabilities).mean(0).cpu())
    return torch.cat(result).numpy()


def evaluate(model, valid):
    probabilities = predict(model, valid)
    truth = y[val_ids]
    true_prob = probabilities[np.arange(len(truth)), truth]
    loss = float(-np.log(true_prob.clip(1e-9)).mean())
    accuracy = float((probabilities.argmax(1) == truth).mean())
    return loss, accuracy
```

### Likely questions
- **What does a convolution do?** It slides small learned filters over the image to find patterns such as edges and textures.
- **Why max pooling?** It reduces the grid from 8×8 to 4×4 and keeps the strongest responses.
- **What does batch normalization do?** It keeps activations in a stable range, which makes training steadier.
- **Why augment?** It shows the model more variety and reduces overfitting.

---

## Person 2: SkipCNN + RGB encoder

### Your model
**Idea:** residual blocks add the input back to the output: `ReLU(x + change(x))`.

```text
224×8×8 → conv 1×1 (128) → residual block (128) → conv 3×3, stride 2 (256, 4×4)
        → residual block (256) → classifier → 11
```

- **Input:** photo only.
- **Activation:** SiLU inside the blocks, ReLU after each addition.
- **Loss and optimizer:** cross-entropy and AdamW.
- **Result:** 97.47% with 8 views, the **best single model**. It starts at 51.05% after epoch 1.
- **Strength:** shortcuts make training easier. **Weakness:** more parameters than LocalCNN.

### Your shared part
**Code:** `pixel_encoder`, `SceneModel`

- Five stride-2 steps shrink the photo: 256 → 128 → 64 → 32 → 16 → 8.
- The channels grow: 3 → 32 → 64 → 96 → 160 → 224.
- SkipCNN and DeepCNN have two residual blocks in each of the last four stages. GateCNN has one residual block and a gate. The others use a plain convolution.
- `SceneModel` joins the encoder with each person's model.

### Your code

**Your model: `Residual`, `SkipCNN`** (notebook section 3)

The key line is `torch.relu(x + self.change(x))`.

```python
class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.change = nn.Sequential(
            conv(channels, channels),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return torch.relu(x + self.change(x))


class SkipCNN(nn.Sequential):
    def __init__(self, inputs, width):
        super().__init__(
            conv(inputs, width, 1),
            Residual(width),
            conv(width, 2 * width, stride=2),
            Residual(2 * width),
            classifier(2 * width),
        )
```

**RGB encoder and complete model** (notebook section 3)

Builds the encoder, joins it to each model, then checks that the output shape is `(2, 11)`.

```python
def pixel_encoder(architecture):
    layers = [conv(3, 32, stride=2), conv(32, 32)]
    previous = 32
    for width in (64, 96, 160, 224):
        layers.append(conv(previous, width, stride=2))
        if architecture in (SkipCNN, DeepCNN):
            layers.extend([Residual(width), Residual(width)])
        elif architecture is GateCNN:
            layers.extend([Residual(width), ChannelGate(width)])
        else:
            layers.append(conv(width, width))
        previous = width
    return nn.Sequential(*layers)


class SceneModel(nn.Module):
    def __init__(self, architecture, use_rgb):
        super().__init__()
        self.encoder = pixel_encoder(architecture) if use_rgb else None
        self.rgb_only = use_rgb and architecture in (LocalCNN, SkipCNN, DeepCNN)
        channels = 224 if use_rgb else 0
        if not self.rgb_only:
            channels += features.shape[-1]
        if architecture is DetailCNN:
            channels += 22
        self.network = architecture(channels, width=128 if use_rgb else 48)

    def forward(self, tiles, pixels=None):
        if self.encoder is not None:
            learned = self.encoder(pixels)
            tiles = learned if self.rgb_only else torch.cat([tiles, learned], dim=1)
        return self.network(tiles)


for architecture in architectures:
    example = SceneModel(architecture, RGB).eval()
    with torch.no_grad():
        inputs = 74 if architecture is DetailCNN else 52
        scores = example(torch.zeros(2, inputs, 8, 8), torch.zeros(2, 3, 256, 256))
    assert scores.shape == (2, 11)
    count = sum(p.numel() for p in example.parameters())
    layers = sum(isinstance(m, nn.Conv2d) for m in example.modules())
    print(f"{architecture.__name__:12} {count:>10,} parameters | {layers:2} convolution layers")
del example
```

### Likely questions
- **Why do skip connections help?** Gradients can pass through the shortcut, which reduces the vanishing gradient problem.
- **Is this ResNet?** It uses the same residual idea, but it is our own smaller network, not pretrained.
- **Why add instead of concatenate?** Adding keeps the number of channels the same, and the block only has to learn a correction.
- **Why is this model used in the test script?** It has the highest accuracy of any single model and needs only the photo.

---

## Person 3: BranchCNN + full training process

### Your model
**Idea:** look at small and large areas at the same time with parallel filters.

```text
276×8×8 → conv 1×1 (128) → [1×1 (64) | 3×3 (128) | 5×5 (64)] → join (256)
        → average pooling (4×4) → conv 3×3 (256) → classifier → 11
```

- **Input:** 224 learned channels + 52 measurements = 276.
- **Activation:** SiLU.
- **Loss and optimizer:** cross-entropy and AdamW.
- **Result:** 96.60% with 8 views. It starts at 80.71% after epoch 1, the highest start of all six.
- **Strength:** the fewest parameters. **Weakness:** the lowest single-model accuracy, but it is still part of the best ensemble.

### Your shared part
**Code:** `fit`, `train_models`, training log

- `fit` creates the model, optimizer and schedule, then trains for 45 epochs.
- After each epoch it checks validation loss and saves the weights if they are the best so far.
- `train_models` trains the six models one after another and frees GPU memory between them.

### Your code

**Your model: `Branches`, `BranchCNN`** (notebook section 3)

The key line is `torch.cat`, which joins the three filter sizes.

```python
class Branches(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.small = conv(width, width // 2, 1)
        self.medium = conv(width, width, 3)
        self.large = conv(width, width // 2, 5)

    def forward(self, x):
        return torch.cat([self.small(x), self.medium(x), self.large(x)], dim=1)


class BranchCNN(nn.Sequential):
    def __init__(self, inputs, width):
        super().__init__(
            conv(inputs, width, 1),
            Branches(width),
            nn.AvgPool2d(2),
            conv(2 * width, 2 * width),
            classifier(2 * width),
        )
```

**List of the six models** (notebook section 3)

The order in which the models are trained.

```python
architectures = [LocalCNN, SkipCNN, BranchCNN, GateCNN, DeepCNN, DetailCNN]
```

**Train one model: `fit`** (notebook section 5)

Creates the model, AdamW and OneCycleLR, trains each epoch, and keeps the best weights.

```python
def fit(architecture, maps, full=False):
    name = architecture.__name__
    stage = f"full_{FINAL_EPOCHS}" if full else "split"
    epochs = FINAL_EPOCHS if full else EPOCHS
    run = WORK / run_name / stage
    run.mkdir(parents=True, exist_ok=True)
    best = run / f"{name}_best.pt"
    latest = run / f"{name}_latest.pt"
    # Match the initialization seed and data recipe of the shallow residual network.
    seed = SEED + architectures.index(SkipCNN if architecture is DeepCNN else architecture)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    model = SceneModel(architecture, RGB).to(DEVICE, memory_format=torch.channels_last)
    train = loader(all_ids if full else train_ids, maps, training=True, crop=model.rgb_only)
    if full:
        # Continue from our own best split model. Keep its input normalization.
        source = run.parent / "split" / best.name
        model.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
    else:
        valid = loader(val_ids, maps)

    peak_lr = 0.002 if RGB else 0.005
    if full:
        peak_lr *= 0.1
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.015)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=peak_lr, epochs=epochs, steps_per_epoch=len(train), pct_start=0.12
    )
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    components = {"model": model, "optimizer": optimizer, "schedule": schedule, "scaler": scaler}
    history, best_loss = resume(latest, components)

    print(f"{name} | {stage} | {epochs} epochs")
    for epoch in range(len(history) + 1, epochs + 1):
        start = time.perf_counter()
        loss = train_epoch(model, train, optimizer, schedule, scaler)
        row = {"epoch": epoch, "train_loss": loss}
        if not full:
            val_loss, accuracy = evaluate(model, valid)
            row.update(val_loss=val_loss, val_accuracy=accuracy)
            if val_loss < best_loss:
                best_loss = val_loss
                save_checkpoint(model.state_dict(), best)
        history.append(row)
        save_progress(latest, components, history, best_loss)
        if epoch == 1 or epoch % 4 == 0 or epoch == epochs:
            print(
                name,
                {k: round(v, 4) for k, v in row.items()},
                f"{time.perf_counter() - start:.1f}s",
            )

    if not full:
        model.load_state_dict(torch.load(best, map_location="cpu", weights_only=True))
    pd.DataFrame(history).to_csv(run / f"{name}_history.csv", index=False)
    result = {"history": history}
    if not full:
        result["val"] = predict(model, valid, views=8)
        score = (result["val"].argmax(1) == y[val_ids]).mean()
        print(f"{name} validation with 8 views: {score:.2%}")
    if full:
        result["test"] = predict(model, loader(test_ids, maps), views=8)
    np.savez(run / f"{name}_probs.npz", **{k: v for k, v in result.items() if k != "history"})
    return result
```

**Train all models: `train_models`** (notebook section 5)

Trains the six models in sequence and frees GPU memory between them.

```python
run_name = f"{MODE}_{key}_s{SEED}_b{BATCH}_e{EPOCHS}"


def train_models(full=False):
    maps = normalize(train_ids)
    results = {}
    for architecture in architectures:
        name = architecture.__name__
        model_maps = maps
        if architecture is DetailCNN:
            details = normalize(train_ids, load_details())
            model_maps = torch.cat([maps, details], dim=1)
            del details
        results[name] = fit(architecture, model_maps, full)
        del model_maps
        gc.collect()
        if DEVICE == "cuda":
            print("Peak allocated GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    return results
```

**Start training** (notebook section 6)

This line produced the training log.

```python
results = train_models()
```

### Likely questions
- **Why three filter sizes?** Cars, houses and fields have different sizes.
- **Is this like Inception?** Yes, it uses the same idea of parallel filters.
- **How do you detect overfitting?** Training loss keeps falling while validation loss rises.
- **Why is training loss higher than validation loss here?** Training uses augmentation, dropout and label smoothing. Validation does not.
- **Why keep the best epoch, not the last?** The last epoch is not always the best on unseen images.

---

## Person 4: GateCNN + one training step

### Your model
**Idea:** channel attention. The model decides how important each channel is for each photo.

```text
276×8×8 → conv 1×1 (256) → depthwise 3×3 → gate
        → conv 1×1 (384) → depthwise 3×3, stride 2 (4×4) → conv 1×1 (384) → gate → classifier → 11

Gate: average each channel → 1×1 conv → SiLU → 1×1 conv → sigmoid → multiply
```

- **Input:** 224 learned channels + 52 measurements = 276.
- **Activation:** SiLU, sigmoid in the gates, and ReLU in the encoder's residual blocks.
- **Loss and optimizer:** cross-entropy and AdamW.
- **Result:** 97.26% with 8 views. It starts at 77.66% after epoch 1.
- **Strength:** 31 convolution layers with only 2.6 million parameters. **Weakness:** a more complex design.

### Your shared part
**Code:** `train_epoch`, `save_checkpoint`, `resume`, `save_progress`

One training step:
1. Clear the old gradients.
2. Forward pass: calculate the 11 scores.
3. Calculate the loss.
4. Backward pass: calculate the gradients.
5. Clip the gradients to a maximum norm of 2.0.
6. Update the weights with AdamW.
7. Update the learning rate.

`best.pt` stores the best weights for prediction. `latest.pt` stores everything needed to resume training.

### Your code

**Your model: `ChannelGate`, `GateCNN`** (notebook section 3)

The key line is `x * self.weights(x)`, which scales each channel.

```python
class ChannelGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weights = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.SiLU(),
            nn.Conv2d(channels // 4, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.weights(x)


class GateCNN(nn.Sequential):
    def __init__(self, inputs, width):
        super().__init__(
            conv(inputs, 2 * width, 1),
            conv(2 * width, 2 * width, groups=2 * width),
            ChannelGate(2 * width),
            conv(2 * width, 3 * width, 1),
            conv(3 * width, 3 * width, stride=2, groups=3 * width),
            conv(3 * width, 3 * width, 1),
            ChannelGate(3 * width),
            classifier(3 * width),
        )
```

**One training step and checkpoints** (notebook section 5)

`train_epoch` has the loss, backward pass and weight update. The other functions save and restore training.

```python
def train_epoch(model, batches, optimizer, schedule, scaler):
    model.train()
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.035)
    total = 0
    for maps, pixels, target in batches:
        maps, pixels, target = maps.to(DEVICE), pixels.to(DEVICE), target.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        logits = forward_view(model, maps, pixels, random.randrange(8))
        loss = loss_fn(logits, target)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        total += loss.item() * len(target)
    return total / len(batches.dataset)


def save_checkpoint(state, path):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def resume(path, components):
    """Recover the training state, or start with an empty history."""
    if not path.exists():
        return [], math.inf
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key, component in components.items():
        component.load_state_dict(state[key])
    if "python_rng" in state:
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if DEVICE == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
    print("Loaded", path.name, "at epoch", len(state["history"]))
    return state["history"], state["best_loss"]


def save_progress(path, components, history, best_loss):
    state = {key: component.state_dict() for key, component in components.items()}
    state["history"] = history
    state["best_loss"] = best_loss
    state["python_rng"] = random.getstate()
    state["torch_rng"] = torch.get_rng_state()
    state["cuda_rng"] = torch.cuda.get_rng_state() if DEVICE == "cuda" else None
    save_checkpoint(state, path)
```

### Likely questions
- **Why sigmoid in the gate?** It gives a weight from 0 to 1, so it can reduce or keep each channel.
- **Is this like SE-Net?** Yes, it is the same squeeze-and-excitation idea.
- **What is a depthwise convolution?** It filters each channel separately, which needs far fewer parameters.
- **What is backpropagation?** It uses the chain rule to calculate how each weight affected the loss.
- **Why clip gradients?** It prevents one very large update from destabilizing training.

---

## Person 5: DetailCNN + features and test inference

### Your model
**Idea:** combine residual blocks, attention and extra measurements to separate similar scenes, especially residential areas.

```text
298×8×8 → conv 1×1 (128) → residual block (128) → conv 3×3, stride 2 (256, 4×4)
        → residual block (256) → residual block (256) → gate → classifier → 11
```

- **Input:** 224 learned channels + 52 measurements + 22 extra measurements = 298.
- **Activation:** SiLU, ReLU after residual blocks, sigmoid in the gate.
- **Loss and optimizer:** cross-entropy and AdamW.
- **Result:** 97.26% with 8 views. It starts at 72.04% after epoch 1.
- **Strength:** the richest input. **Weakness:** adding it to the four-model ensemble did not help (98.21% against 98.30%).

### Your shared part
**Code:** `tile_mean`, `edge_maps`, `describe`, `detail_maps`, feature cache, `split_predictions`, `build_final_results`

- The photo is cut into 8×8 tiles, and each tile is measured.
- The 52 measurements are 12 color values + 10 edge and texture values at 4 scales.
- The 22 extra ones cover greenness, color range, bright objects, dark gaps and corners.
- `split_predictions` loads the saved best weights and predicts the test photos. **Inference means using the trained weights without training again.**

### Your code

**Your model: `DetailCNN`** (notebook section 3)

It uses `Residual` from Person 2 and `ChannelGate` from Person 4.

```python
class DetailCNN(nn.Sequential):
    def __init__(self, inputs, width):
        super().__init__(
            conv(inputs, width, 1),
            Residual(width),
            conv(width, 2 * width, stride=2),
            Residual(2 * width),
            Residual(2 * width),
            ChannelGate(2 * width),
            classifier(2 * width),
        )
```

**The 52 measurements** (notebook section 2)

Color, edge and texture values for each tile.

```python
def tile_mean(image):
    return cv2.resize(image, (8, 8), interpolation=cv2.INTER_AREA)


def tile_std(image):
    variance = tile_mean(image**2) - tile_mean(image) ** 2
    return np.sqrt(np.maximum(variance, 0))


def edge_maps(gray):
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    strength = cv2.magnitude(dx, dy)
    average = tile_mean(strength)
    maps = [average, tile_std(strength)]
    # Double the angle with cos(2a) = cos²(a) - sin²(a).
    cosine = dx / (strength + 1e-6)
    sine = dy / (strength + 1e-6)
    for harmonic in (2, 4):
        cosine, sine = cosine**2 - sine**2, 2 * cosine * sine
        alignment = cv2.magnitude(tile_mean(strength * cosine), tile_mean(strength * sine))
        maps.append(alignment / (average + 1e-6))

    detail = cv2.absdiff(gray, cv2.GaussianBlur(gray, (5, 5), 1))
    maps.extend([tile_mean(detail), tile_std(detail), tile_std(gray)])
    for threshold in (0.03, 0.12, 0.4):
        maps.append(tile_mean((strength > threshold).astype(np.float32)))
    return maps


def describe(path):
    rgb = read_rgb(path).astype(np.float32) / 255
    tiles = rgb.reshape(8, 32, 8, 32, 3)
    colors = [tile_mean(rgb), tile_std(rgb), tiles.min((1, 3)), tiles.max((1, 3))]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = []
    # 256, 128, 64 and 32 pixels per side.
    for scale in range(4):
        edges.extend(edge_maps(gray))
        gray = cv2.pyrDown(gray)
    return np.concatenate(colors + [np.stack(edges, axis=2)], axis=2)
```

**Show the measurements** (notebook section 2)

Plots three of the maps beside the original photo.

```python
example_id = train_ids[y[train_ids] == classes.index("medium_residential")][0]
photo = read_rgb(paths[example_id])
example_maps = describe(paths[example_id])
fig, axes = plt.subplots(1, 4, figsize=(12, 3))
images = [photo, example_maps[:, :, :3], example_maps[:, :, 12], example_maps[:, :, 14]]
titles = ["Original photograph", "Average tile colors", "Edge strength", "Parallel alignment"]
for ax, image, title in zip(axes, images, titles):
    ax.imshow(image, cmap="viridis")
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.show()
```

**Feature cache** (notebook section 2)

Calculates the measurements once and saves them.

```python
# Cache the maps once. Keep the row order tied to the two CSV files.
digest = hashlib.sha256()
for table in ("labels.csv", "test.csv"):
    digest.update((ROOT / table).read_bytes())
key = digest.hexdigest()[:12]
cache = WORK / f"tiles_v1_{key}.npy"
if not cache.exists():
    features = np.empty((len(paths), 8, 8, 52), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i, maps in enumerate(pool.map(describe, paths)):
            features[i] = maps
            if (i + 1) % 2000 == 0:
                print("Processed", i + 1, "images")
    np.save(cache, features)
else:
    features = np.load(cache)
assert features.shape == (len(paths), 8, 8, 52) and np.isfinite(features).all()
print("Maps", features.shape)
```

**The 22 extra measurements** (notebook section 2)

Greenness, color range, bright objects, dark gaps and corners.

```python
def detail_maps(path):
    """Measure vegetation, contrast, corners and objects at three sizes."""
    rgb = read_rgb(path).astype(np.float32) / 255
    red, green, blue = cv2.split(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    greenness = 2 * green - red - blue
    color_range = rgb.max(2) - rgb.min(2)
    maps = [
        tile_mean(greenness),
        tile_std(greenness),
        tile_mean(color_range),
        tile_std(color_range),
    ]

    # A top hat isolates small bright structures. A black hat finds dark gaps.
    for size in (5, 11, 21):
        kernel = np.ones((size, size), np.uint8)
        bright = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        corners = cv2.cornerMinEigenVal(gray, blockSize=size)
        for signal in (bright, dark, np.sqrt(np.maximum(corners, 0))):
            maps.extend([tile_mean(signal), tile_std(signal)])
    return np.stack(maps, axis=2)


def load_details():
    file = WORK / f"details_v1_{key}.npy"
    if not file.exists():
        with ThreadPoolExecutor(max_workers=4) as pool:
            values = np.stack(list(pool.map(detail_maps, paths)))
        np.save(file, values)
    else:
        values = np.load(file)
    assert values.shape == (len(paths), 8, 8, 22) and np.isfinite(values).all()
    return values
```

**Test inference** (notebook section 8)

Loads the best weights and predicts the test photos without training.

```python
def split_predictions(name, maps):
    """Read matching eight-view test probabilities or generate them from the best weights."""
    folder = WORK / run_name / "split"
    weights = folder / f"{name}_best.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"Missing {weights}. Check MODE and run the validation stage first.")

    cache = folder / f"{name}_test_8views.npz"
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    ids = test.image_id.to_numpy(dtype=str)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if saved["weights"].item() == digest and np.array_equal(saved["ids"], ids):
                probs = saved["test"]
                if probs.shape == (len(ids), len(classes)) and np.allclose(probs.sum(1), 1):
                    print(name, "loaded saved test predictions")
                    return probs

    print(name, "predicting from", weights.name)
    architecture = next(a for a in architectures if a.__name__ == name)
    model = SceneModel(architecture, RGB)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.to(DEVICE, memory_format=torch.channels_last)
    if architecture is DetailCNN:
        maps = torch.cat([maps, normalize(train_ids, load_details())], dim=1)
    probs = predict(model, loader(test_ids, maps), views=8)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(cache, test=probs, ids=ids, weights=digest)
    return probs


def build_final_results():
    if USE_ALL_LABELS:
        return train_models(full=True)

    # Validation probabilities have 2,296 rows. Test predictions must have 1,100.
    maps = None
    outputs = {}
    for name in selected:
        if "test" in results[name]:
            outputs[name] = results[name]
        else:
            if maps is None:
                maps = normalize(train_ids)
            outputs[name] = {"test": split_predictions(name, maps)}
    return outputs


final_results = build_final_results()
```

### Likely questions
- **Are the measurements learned?** No. They are fixed calculations. The network learns how to use them.
- **Why add them if the CNN can learn features?** They give useful information from the start. The three models that use them had higher accuracy after epoch 1.
- **Why did the extra measurements not improve the ensemble?** The other models probably already captured most of that information.
- **Why use evaluation mode for inference?** It turns off dropout and makes batch normalization use its saved statistics.

---

## Person 6: DeepCNN + results and conclusion

### Your model
**Idea:** SkipCNN with more residual blocks, to test whether **a deeper CNN helps**.

```text
224×8×8 → conv 1×1 (128) → 2 residual blocks (128) → conv 3×3, stride 2 (256, 4×4)
        → 3 residual blocks (256) → classifier → 11
```

- **Input:** photo only.
- **Activation:** SiLU inside the blocks, ReLU after each addition.
- **Loss and optimizer:** cross-entropy and AdamW.
- **Result:** 97.26% with 8 views. It starts at 46.04% after epoch 1, the lowest start of all six.
- **Strength:** the most capacity. **Weakness:** the largest model, at 8.2 million parameters, without better accuracy.

### Your shared part
**Code:** `ensemble`, `combine`, learning curves, confusion matrix, errors, submission CSV

- The ensemble averages the models' probabilities.
- Best combination: LocalCNN + BranchCNN + GateCNN + SkipCNN, with **2,257 of 2,296 correct (98.30%)**.
- The biggest error is medium residential predicted as dense residential: 16 of 39 errors.
- The last cell saves the 1,100 Kaggle predictions to `submission_v9.csv`.

### Your code

**Your model: `DeepCNN`** (notebook section 3)

The same design as SkipCNN, with 5 residual blocks instead of 2.

```python
class DeepCNN(nn.Sequential):
    def __init__(self, inputs, width):
        super().__init__(
            # Keep the 8 x 8 layout for the first two blocks.
            conv(inputs, width, 1),
            Residual(width),
            Residual(width),
            # Reduce the grid to 4 x 4 and double the channels.
            conv(width, 2 * width, stride=2),
            Residual(2 * width),
            Residual(2 * width),
            Residual(2 * width),
            classifier(2 * width),
        )
```

**Scores and ensemble selection** (notebook section 7)

Compares the models, tests six combinations, and reports the best one.

```python
def ensemble(outputs, part):
    assert len(outputs) > 0
    return np.mean([item[part] for item in outputs.values()], axis=0)


truth = y[val_ids]
rows = []
for name, result in results.items():
    history = pd.DataFrame(result["history"])
    best = history.loc[history.val_loss.idxmin()]
    score = (result["val"].argmax(1) == truth).mean()
    rows.append([name, int(best.epoch), best.val_accuracy, score])
scores = pd.DataFrame(rows, columns=["network", "best_epoch", "one_view", "eight_views"])
print(scores.to_string(index=False, float_format=lambda x: f"{x:.2%}"))
# Keep the same three networks in every comparison.
core = ["LocalCNN", "BranchCNN", "GateCNN"]
candidates = {
    "v8": core + ["SkipCNN"],
    "Replace SkipCNN": core + ["DeepCNN"],
    "Add DeepCNN": core + ["SkipCNN", "DeepCNN"],
    "Add DetailCNN": core + ["SkipCNN", "DetailCNN"],
    "Replace SkipCNN and add DetailCNN": core + ["DeepCNN", "DetailCNN"],
    "All six": core + ["SkipCNN", "DeepCNN", "DetailCNN"],
}


def combine(outputs, names, part):
    return ensemble({name: outputs[name] for name in names}, part)


counts = {}
for title, names in candidates.items():
    decisions = combine(results, names, "val").argmax(1)
    counts[title] = int((decisions == truth).sum())
    print(f"{title:36} {counts[title]} correct  {counts[title] / len(truth):.2%}")

winner = max(candidates, key=lambda title: (counts[title], -len(candidates[title])))
selected = candidates[winner]
print("Selected", ", ".join(selected))
baseline = combine(results, candidates["v8"], "val").argmax(1)
val_probs = combine(results, selected, "val")
predicted = val_probs.argmax(1)
old_correct = baseline == truth
new_correct = predicted == truth
print(f"Four reference models: {old_correct.sum()}/{len(truth)} ({old_correct.mean():.2%})")
print("Errors corrected:", int((~old_correct & new_correct).sum()))
print("New errors:", int((old_correct & ~new_correct).sum()))
print(f"Change: {100 * (new_correct.mean() - old_correct.mean()):+.2f} percentage points")
correct = int((truth == predicted).sum())
print(f"Ensemble validation: {correct}/{len(truth)} correct ({correct / len(truth):.2%})")
print(
    classification_report(
        truth,
        predicted,
        labels=range(len(classes)),
        target_names=classes,
        digits=3,
        zero_division=0,
    )
)
mistakes = pd.DataFrame(
    {
        "true": np.array(classes)[truth],
        "predicted": np.array(classes)[predicted],
    }
)
print("Most frequent errors")
print(mistakes[truth != predicted].value_counts().head(5).to_string())

# Track the most frequent error from v8 separately.
medium = classes.index("medium_residential")
dense = classes.index("dense_residential")
for name, prediction in [("Reference", baseline), ("Selected ensemble", predicted)]:
    count = ((truth == medium) & (prediction == dense)).sum()
    print(f"{name}: {count} medium residential images called dense")
```

**Learning curves and confusion matrix** (notebook section 7)

Shows how training progressed and which classes are confused.

```python
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for name, result in results.items():
    h = pd.DataFrame(result["history"])
    axes[0].plot(h.epoch, h.train_loss, label=name)
    axes[1].plot(h.epoch, h.val_accuracy * 100, label=name)
axes[0].set(xlabel="Epoch", ylabel="Training loss", title="Cross-entropy with label smoothing")
axes[1].set(xlabel="Epoch", ylabel="Validation accuracy (%)", title="Single view before ensembling")
for ax in axes:
    ax.grid(alpha=0.2)
    ax.legend(ncol=2, fontsize=9)
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(10, 8))
ConfusionMatrixDisplay.from_predictions(
    truth,
    predicted,
    labels=range(len(classes)),
    display_labels=classes,
    xticks_rotation=50,
    cmap="Blues",
    colorbar=False,
    ax=ax,
)
ax.set_title("Validation images by true and predicted class")
plt.tight_layout()
plt.show()
```

**Most confident errors** (notebook section 7)

Shows the six wrong predictions with the highest confidence.

```python
wrong = np.flatnonzero(truth != predicted)
print(len(wrong), "validation errors")
hardest = wrong[np.argsort(-val_probs[wrong].max(axis=1))[:6]]
fig, axes = plt.subplots(2, 3, figsize=(11, 7))
for ax in axes.flat:
    ax.axis("off")
for ax, i in zip(axes.flat, hardest):
    ax.imshow(read_rgb(paths[val_ids[i]]))
    ax.set_title(
        f"True  {classes[truth[i]]}\nPredicted  {classes[predicted[i]]} ({val_probs[i].max():.1%})",
        fontsize=10,
    )
plt.tight_layout()
plt.show()
```

**Submission CSV** (notebook section 8)

Checks the predictions and saves them in the Kaggle format.

```python
test_probs = combine(final_results, selected, "test")
assert test_probs.shape == (len(test), len(classes))
assert np.isfinite(test_probs).all() and np.allclose(test_probs.sum(1), 1, atol=1e-5)

submission = test[["image_id"]].copy()
submission["label"] = np.array(classes)[test_probs.argmax(1)]
assert submission.columns.tolist() == sample.columns.tolist() == ["image_id", "label"]
assert submission.image_id.is_unique and submission.image_id.equals(test.image_id)
assert submission.label.isin(classes).all()
output = PROJECT / "submission_v9.csv"
temporary = output.with_suffix(".tmp")
submission.to_csv(temporary, index=False)
pd.testing.assert_frame_equal(pd.read_csv(temporary, dtype=str), submission, check_dtype=False)
temporary.replace(output)
print(f"Saved {len(submission)} predictions to {output}")
print(submission.head().to_string(index=False))
print(submission.label.value_counts())
```

### Likely questions
- **Did the deeper model help?** No clear improvement: 97.26% against 97.47% for SkipCNN, a difference of about 5 images.
- **Is deeper always worse, then?** We cannot say that. This is one seed and one split.
- **Why does an ensemble help?** Models make different mistakes, and averaging can cancel some of them.
- **Is 98.30% the test accuracy?** No. It is validation accuracy, and it may be slightly optimistic because the same images were used to choose the ensemble.
- **What does "v8" mean in the results table?** It names the group of four reference models from the previous version. They were trained again in v9.

---

## Test script and saved weights

**Saved weights:** all six models are saved as `<model name>_best.pt` in:

```text
work/v9/rgb_tiles_b48c4a8d2372_s42_b16_e45/split/
```

**Best single model for the test script:** SkipCNN, using `SkipCNN_best.pt`. It needs only the photo, so new images need no hand-made measurements.

**What the script must do:**
1. Load `SkipCNN_best.pt`.
2. Read every photo in the folder from the flash drive.
3. Prepare each photo exactly as in the notebook.
4. Predict the class without training.
5. Write a CSV with the same columns as Kaggle:

```text
image_id,label
00256416b908,parking_lot
```

**Likely questions**
- **Why not use the ensemble?** The doctor asked for the best single model. The ensemble scores higher (98.30%) but needs four models and the measurements.
- **Can we know the accuracy on the 10 photos?** Only if the correct labels are provided.

### Before the discussion
- [ ] The test script is ready and tested on 10 photos.
- [ ] `SkipCNN_best.pt` is on the laptop, with a backup copy.
- [ ] The laptop can run the script without internet.
- [ ] `v9.ipynb` opens with all its outputs visible.
- [ ] Everyone can draw their model and answer the loss, activation and optimizer questions.
