# Parasite egg detection

Finds intestinal parasite eggs in microscope images, draws a box around each one and names its species (11 species). It compares a YOLO26s detector trained from scratch, the same detector fine-tuned from COCO weights, and a ResNet-18 whole-image classifier as the baseline.

![One test image: the detected egg, the detector's occlusion map and the classifier's Grad-CAM](docs/images/example.jpg)

*An Ascaris lumbricoides egg from the test split. Left: the detection. Middle and right: the regions each model relied on.*

> This is a research project, not a medical device. Do not use it for diagnosis.

## Results

Held-out test split, 1,650 images (150 per species), RTX 4070 Laptop GPU:

| Model | Starting weights | mAP@0.5 | mAP@0.5:0.95 | Species accuracy | Training |
|---|---|---|---|---|---|
| **YOLO26s, fine-tuned** | COCO | 0.994 | **0.941** | 0.997 | 30 epochs, 0.94 h |
| YOLO26s, from scratch | random | 0.993 | 0.936 | 0.992 | 70 epochs, 2.16 h |
| ResNet-18 baseline | ImageNet | – | – | 0.999 | 15 epochs, 0.54 h |

- Fine-tuning gave the best boxes in less than half the training time.
- The classifier names the species slightly more often, but it cannot locate the egg, and its heat maps fall mostly outside it.
- Each model was trained once, with one seed, so small differences may not hold.

![Validation mAP@0.5:0.95 per epoch for both detectors](docs/images/learning_curves.png)

<details>
<summary>Confusion matrix of the fine-tuned detector</summary>

![Confusion matrix of the fine-tuned detector on the test split](docs/images/confusion_matrix.png)

</details>

The method, per-species scores and limitations are in [docs/results.md](docs/results.md).

## Setup

You need Windows 11, an NVIDIA GPU and Python 3.13 with a CUDA build of torch 2.6.0 and torchvision 0.21.0 already installed. In PowerShell:

```powershell
git clone https://github.com/SecCodeSmith/parasite-eggs.git
cd parasite-eggs
python -m venv --system-site-packages .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e . --no-deps
.venv\Scripts\python -m parasite_eggs check-gpu
```

The dataset and the trained weights are not in this repository. Get `Chula-ParasiteEgg-11.zip` from [IEEE DataPort](https://doi.org/10.21227/vyh8-4h71) and put it in the project root.

## Quick start

```powershell
.venv\Scripts\python -m parasite_eggs prepare          # archive -> data/yolo
.venv\Scripts\python -m parasite_eggs train --smoke    # 2-minute check of the setup
.venv\Scripts\python -m parasite_eggs train --config configs\yolo_pretrained.yaml
.venv\Scripts\python -m parasite_eggs evaluate --weights runs\detect\yolo26s_pretrained\weights\best.pt
.venv\Scripts\python -m parasite_eggs serve --weights runs\detect\yolo26s_pretrained\weights\best.pt
```

`serve` opens a local demo at http://127.0.0.1:8000/ where you can try test samples or your own images.

There are also commands for data analysis, prediction on a folder, the baseline, model comparison and heat maps. [docs/usage.md](docs/usage.md) covers every command and option.

## Tests

```powershell
.venv\Scripts\python -m pip install pytest pytest-cov
.venv\Scripts\python -m pytest -m "not gpu"
```

The tests use small synthetic data, so they need neither the dataset nor a GPU. Leave out `-m "not gpu"` to include the GPU tests.

## Project layout

| Path | Content |
|---|---|
| `src/parasite_eggs/` | Package and command line; `web/` holds the demo page |
| `configs/` | Training settings for the three models |
| `tests/` | pytest suite |
| `docs/` | Usage reference, results and images |
| `openspec/` | Specifications and design notes |

## Licence

The code is released under the [MIT licence](LICENSE). It depends on Ultralytics, which is not included here and is licensed under AGPL-3.0. Distributing this project together with Ultralytics, or offering it as a network service, must also meet the AGPL-3.0 terms.

The microscope image in `docs/images/example.jpg` comes from the Chula-ParasiteEgg-11 dataset, [Parasitic Egg Detection and Classification in Microscopic Images](https://doi.org/10.21227/vyh8-4h71), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It was cropped and resized, and the box and heat maps were added. The dataset is described in the [ICIP 2022 challenge paper](https://arxiv.org/abs/2208.06063).
