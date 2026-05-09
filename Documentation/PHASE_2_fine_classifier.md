# Phase 2: Stage 2 Fine Species Classifier

> **Goal:** Train a small image classifier that, given a tight crop of one subject (e.g. a single insect), names the species.

This is the on-tap brain of SeeGreen. It only runs when the user taps a box, so latency budget is generous (200-500 ms is fine). The ML problem is much easier than Phase 1 because classification on a clean crop is a well-trodden transfer-learning problem.

---

## 1. Success Criteria

You have a model file `models/species_classifier_v1.pt` and a metadata file `data/species_metadata.json` such that:

- The model handles **at least 60 species** drawn from the regional pack.
- **Top-1 validation accuracy >= 70%** across all classes.
- **Top-3 validation accuracy >= 88%**.
- The model loads on a Pi 5 in <2 seconds and runs inference on a single crop in <500 ms (we will measure this in Phase 3, but Phase 2 picks a model size that makes it likely).
- Calibration is sane: when the model says "90% confident", it is right at least ~85% of the time on the validation set.

---

## 2. Prerequisites

- Phase 1 complete (or at least the venv set up). Phase 2 does not strictly *require* the Phase 1 detector to exist; you can do them in parallel.
- A GPU strongly recommended for training (CPU works but a 20-epoch run takes hours).
- ~20 GB free disk for downloaded species crops.
- Internet access during dataset assembly.

---

## 3. Time Budget

1 weekend.

| Activity | Estimated time |
|---|---|
| Pick species list (3.4) | 1-2 hours |
| Fetch images from iNaturalist (3.5) | 2-4 hours of clock time, mostly idle while it downloads |
| Clean and split (3.6) | 1-2 hours |
| Train (3.7) | 1-2 hours of clock time |
| Eval and calibration (3.8) | 1-2 hours |
| Write metadata file (3.9) | 1-2 hours |

---

## 4. What You'll Learn

- The standard PyTorch transfer-learning pattern (freeze backbone, train head, unfreeze, fine-tune).
- How `timm` makes pretrained backbones a one-liner.
- Calibration via temperature scaling.
- The difference between top-1 and top-k accuracy and why top-3 matters for a UX where a species card can show "did you mean..." alternatives.

---

## 5. Vibe-Codeability: ~75%

Most of the code in this phase is canonical and AI-writeable. Decisions you must make yourself:

- The species list (regional and personal taste).
- How aggressively to filter low-quality images.
- How many images per species is "enough" before you stop scraping.

---

## 6. Phase 2 Workflow Overview

```
species_list.yaml ──► fetch_inat.py ──► data/raw/species/<latin_name>/*.jpg
                                                  │
                                                  ▼
                                         clean_and_split.py
                                                  │
                                                  ▼
                                  data/processed/species_v1/
                                      train/<latin_name>/
                                      val/<latin_name>/
                                                  │
                                                  ▼
                                       train_classifier.py
                                                  │
                                                  ▼
                                     models/species_classifier_v1.pt
                                                  │
                                                  ▼
                                          calibrate.py
                                                  │
                                                  ▼
                                  models/species_classifier_v1.calibrated.pt
                                                  │
                                                  ▼
                                       species_metadata.json
```

---

## 7. Step-by-Step

### Step 2.1: Decide species scope

The default region is Northern Europe deciduous / mixed forest (per the overall plan). For v1, target **80 species** distributed across the coarse classes:

| Coarse class | Suggested species count |
|---|---|
| insect | 20 |
| spider | 5 |
| bird | 20 |
| mammal | 5 |
| reptile_amphibian | 3 |
| flower | 15 |
| leaf (tree species) | 10 |
| fruit_or_seed | 0 (optional) |
| mushroom | 2 |
| bark | 0 (optional, often inferable from leaf) |

Create `data/species_list.yaml`:

```yaml
# Phase 2 species list. Latin names ARE the source of truth.
# Common name is for display. Coarse class must match Phase 1 classes.
# Region: Northern Europe deciduous forest, default v1.

species:
  # ============== INSECTS ==============
  - latin: Bombus terrestris
    common: Buff-tailed bumblebee
    coarse: insect
  - latin: Apis mellifera
    common: Western honey bee
    coarse: insect
  - latin: Vanessa atalanta
    common: Red admiral butterfly
    coarse: insect
  - latin: Pieris rapae
    common: Small white butterfly
    coarse: insect
  - latin: Aglais io
    common: European peacock butterfly
    coarse: insect
  - latin: Coccinella septempunctata
    common: Seven-spot ladybird
    coarse: insect
  - latin: Rhagonycha fulva
    common: Common red soldier beetle
    coarse: insect
  - latin: Episyrphus balteatus
    common: Marmalade hoverfly
    coarse: insect
  - latin: Vespula vulgaris
    common: Common wasp
    coarse: insect
  - latin: Anax imperator
    common: Emperor dragonfly
    coarse: insect
  - latin: Chorthippus brunneus
    common: Common field grasshopper
    coarse: insect
  - latin: Forficula auricularia
    common: Common earwig
    coarse: insect
  - latin: Formica rufa
    common: Red wood ant
    coarse: insect
  - latin: Lasius niger
    common: Black garden ant
    coarse: insect
  - latin: Pyrrhocoris apterus
    common: Firebug
    coarse: insect
  - latin: Gerris lacustris
    common: Common pond skater
    coarse: insect
  - latin: Mantis religiosa
    common: European mantis
    coarse: insect
  - latin: Lucanus cervus
    common: European stag beetle
    coarse: insect
  - latin: Geotrupes stercorarius
    common: Dor beetle
    coarse: insect
  - latin: Ischnura elegans
    common: Blue-tailed damselfly
    coarse: insect

  # ============== SPIDERS ==============
  - latin: Araneus diadematus
    common: European garden spider
    coarse: spider
  - latin: Pisaura mirabilis
    common: Nursery web spider
    coarse: spider
  - latin: Salticus scenicus
    common: Zebra jumping spider
    coarse: spider
  - latin: Tegenaria domestica
    common: Common house spider
    coarse: spider
  - latin: Misumena vatia
    common: Goldenrod crab spider
    coarse: spider

  # ============== BIRDS ==============
  - latin: Erithacus rubecula
    common: European robin
    coarse: bird
  - latin: Cyanistes caeruleus
    common: Eurasian blue tit
    coarse: bird
  - latin: Parus major
    common: Great tit
    coarse: bird
  - latin: Turdus merula
    common: Common blackbird
    coarse: bird
  - latin: Passer domesticus
    common: House sparrow
    coarse: bird
  - latin: Fringilla coelebs
    common: Common chaffinch
    coarse: bird
  - latin: Corvus corone
    common: Carrion crow
    coarse: bird
  - latin: Pica pica
    common: Eurasian magpie
    coarse: bird
  - latin: Columba palumbus
    common: Common wood pigeon
    coarse: bird
  - latin: Streptopelia decaocto
    common: Eurasian collared dove
    coarse: bird
  - latin: Sitta europaea
    common: Eurasian nuthatch
    coarse: bird
  - latin: Dendrocopos major
    common: Great spotted woodpecker
    coarse: bird
  - latin: Garrulus glandarius
    common: Eurasian jay
    coarse: bird
  - latin: Carduelis carduelis
    common: European goldfinch
    coarse: bird
  - latin: Phylloscopus collybita
    common: Common chiffchaff
    coarse: bird
  - latin: Troglodytes troglodytes
    common: Eurasian wren
    coarse: bird
  - latin: Sturnus vulgaris
    common: Common starling
    coarse: bird
  - latin: Buteo buteo
    common: Common buzzard
    coarse: bird
  - latin: Anas platyrhynchos
    common: Mallard
    coarse: bird
  - latin: Larus argentatus
    common: European herring gull
    coarse: bird

  # ============== MAMMALS ==============
  - latin: Sciurus vulgaris
    common: Red squirrel
    coarse: mammal
  - latin: Vulpes vulpes
    common: Red fox
    coarse: mammal
  - latin: Capreolus capreolus
    common: European roe deer
    coarse: mammal
  - latin: Lepus europaeus
    common: European hare
    coarse: mammal
  - latin: Erinaceus europaeus
    common: European hedgehog
    coarse: mammal

  # ============== REPTILES / AMPHIBIANS ==============
  - latin: Lacerta agilis
    common: Sand lizard
    coarse: reptile_amphibian
  - latin: Bufo bufo
    common: Common toad
    coarse: reptile_amphibian
  - latin: Rana temporaria
    common: Common frog
    coarse: reptile_amphibian

  # ============== FLOWERS ==============
  - latin: Taraxacum officinale
    common: Common dandelion
    coarse: flower
  - latin: Bellis perennis
    common: Common daisy
    coarse: flower
  - latin: Trifolium repens
    common: White clover
    coarse: flower
  - latin: Trifolium pratense
    common: Red clover
    coarse: flower
  - latin: Anemone nemorosa
    common: Wood anemone
    coarse: flower
  - latin: Hyacinthoides non-scripta
    common: Common bluebell
    coarse: flower
  - latin: Primula vulgaris
    common: Common primrose
    coarse: flower
  - latin: Ranunculus acris
    common: Meadow buttercup
    coarse: flower
  - latin: Achillea millefolium
    common: Yarrow
    coarse: flower
  - latin: Cirsium arvense
    common: Creeping thistle
    coarse: flower
  - latin: Centaurea jacea
    common: Brown knapweed
    coarse: flower
  - latin: Lythrum salicaria
    common: Purple loosestrife
    coarse: flower
  - latin: Geranium robertianum
    common: Herb-Robert
    coarse: flower
  - latin: Lamium album
    common: White dead-nettle
    coarse: flower
  - latin: Symphytum officinale
    common: Common comfrey
    coarse: flower

  # ============== TREE LEAVES ==============
  - latin: Quercus robur
    common: English oak
    coarse: leaf
  - latin: Fagus sylvatica
    common: European beech
    coarse: leaf
  - latin: Betula pendula
    common: Silver birch
    coarse: leaf
  - latin: Acer pseudoplatanus
    common: Sycamore
    coarse: leaf
  - latin: Tilia cordata
    common: Small-leaved lime
    coarse: leaf
  - latin: Aesculus hippocastanum
    common: Horse chestnut
    coarse: leaf
  - latin: Salix caprea
    common: Goat willow
    coarse: leaf
  - latin: Alnus glutinosa
    common: Common alder
    coarse: leaf
  - latin: Sorbus aucuparia
    common: Rowan
    coarse: leaf
  - latin: Fraxinus excelsior
    common: European ash
    coarse: leaf

  # ============== MUSHROOMS ==============
  - latin: Amanita muscaria
    common: Fly agaric
    coarse: mushroom
  - latin: Cantharellus cibarius
    common: Chanterelle
    coarse: mushroom
```

This is a strawman. Edit it to taste before scraping. **Resist the urge to add 200 species**; finish v1 first, then add a v2 list later.

### Step 2.2: Install Phase 2 dependencies

```powershell
pip install pyinaturalist requests pillow tqdm timm scikit-learn
pip freeze > requirements.txt
```

### Step 2.3: Write the iNaturalist fetcher

Create `tools/fetch_inat.py`:

```python
"""Fetch research-grade iNaturalist photos for each species in species_list.yaml.

For each species, queries the iNat API filtered to research-grade observations
within the configured region, downloads up to N medium-size photos.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import requests
import yaml
from PIL import Image
from pyinaturalist import get_observations
from tqdm import tqdm


def slugify(name: str) -> str:
    return name.lower().replace(" ", "_").replace("/", "_")


def fetch_species(
    latin: str,
    out_dir: Path,
    n_target: int,
    place_id: int | None,
    min_image_size: int,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    have = sum(1 for _ in out_dir.glob("*.jpg"))
    if have >= n_target:
        return have

    page = 1
    saved = have
    seen_uuids: set[str] = set()
    while saved < n_target and page <= 10:
        kwargs = dict(
            taxon_name=latin,
            quality_grade="research",
            photos=True,
            per_page=200,
            page=page,
            order_by="votes",
            order="desc",
        )
        if place_id is not None:
            kwargs["place_id"] = place_id
        try:
            resp = get_observations(**kwargs)
        except Exception as e:
            print(f"  api error on {latin} page {page}: {e}")
            break

        results = resp.get("results", [])
        if not results:
            break
        for obs in results:
            if obs["uuid"] in seen_uuids:
                continue
            seen_uuids.add(obs["uuid"])
            for photo in obs.get("photos", []):
                if saved >= n_target:
                    break
                url = photo.get("url") or ""
                if "square" in url:
                    url = url.replace("square", "medium")
                if not url:
                    continue
                fname = out_dir / f"{photo['id']}.jpg"
                if fname.exists():
                    continue
                try:
                    r = requests.get(url, timeout=30)
                    r.raise_for_status()
                    fname.write_bytes(r.content)
                    img = Image.open(fname)
                    if min(img.size) < min_image_size:
                        fname.unlink()
                        continue
                    saved += 1
                except Exception as e:
                    print(f"  download fail {url}: {e}")
                    if fname.exists():
                        fname.unlink()
                time.sleep(0.5)  # be polite to the API
        page += 1
    return saved


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", type=Path, default=Path("data/species_list.yaml"))
    ap.add_argument("--out", type=Path, default=Path("data/raw/species"))
    ap.add_argument("--n", type=int, default=200, help="target images per species")
    ap.add_argument("--place-id", type=int, default=None,
                    help="optional iNat place id; e.g. 97391 for Sweden, omit for global")
    ap.add_argument("--min-size", type=int, default=200,
                    help="discard images whose shorter side is smaller than this in pixels")
    args = ap.parse_args()

    species_list = yaml.safe_load(args.list.read_text())["species"]
    print(f"Fetching {len(species_list)} species, {args.n} images each.")

    for entry in tqdm(species_list, desc="species"):
        latin = entry["latin"]
        out_dir = args.out / slugify(latin)
        n = fetch_species(latin, out_dir, args.n, args.place_id, args.min_size)
        tqdm.write(f"{latin}: {n} images")


if __name__ == "__main__":
    main()
```

Run:

```powershell
python tools/fetch_inat.py --n 200
```

This takes hours. Mostly idle. Run it overnight.

> **Place IDs.** If you want to filter to a region, look up your place at <https://www.inaturalist.org/places>. Country and admin-region pages have a numeric ID in the URL. Pass it via `--place-id`. Filtering helps when a species has very different appearance in different regions; for v1 you can leave it global.

> **Licence.** iNaturalist photos are user-submitted under various Creative Commons terms. They are fine to use for personal training. If you ever distribute the trained model commercially, revisit licensing. Add a `LICENCES.md` note documenting the data source.

### Step 2.4: Clean and split into train/val

Create `tools/clean_and_split.py`:

```python
"""Split per-species image folders into train/val with deduplication."""

from __future__ import annotations

import argparse
import hashlib
import random
import shutil
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from tqdm import tqdm


def hash_image(path: Path) -> str | None:
    try:
        with Image.open(path) as img:
            img = img.convert("RGB").resize((64, 64))
            return hashlib.md5(img.tobytes()).hexdigest()
    except (UnidentifiedImageError, OSError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("data/raw/species"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/species_v1"))
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--min-per-class", type=int, default=30,
                    help="drop classes with fewer than this many usable images")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    train_root = args.out / "train"
    val_root = args.out / "val"
    if args.out.exists():
        shutil.rmtree(args.out)

    species_dirs = sorted(p for p in args.src.iterdir() if p.is_dir())
    kept = []
    dropped = []

    for sp_dir in tqdm(species_dirs, desc="species"):
        seen_hashes: set[str] = set()
        usable: list[Path] = []
        for img_path in sorted(sp_dir.iterdir()):
            h = hash_image(img_path)
            if h is None:
                continue
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            usable.append(img_path)

        if len(usable) < args.min_per_class:
            dropped.append((sp_dir.name, len(usable)))
            continue

        rng.shuffle(usable)
        n_val = max(5, int(len(usable) * args.val_frac))
        val_imgs = usable[:n_val]
        train_imgs = usable[n_val:]

        sp_train = train_root / sp_dir.name
        sp_val = val_root / sp_dir.name
        sp_train.mkdir(parents=True, exist_ok=True)
        sp_val.mkdir(parents=True, exist_ok=True)
        for img in train_imgs:
            shutil.copy(img, sp_train / img.name)
        for img in val_imgs:
            shutil.copy(img, sp_val / img.name)
        kept.append((sp_dir.name, len(train_imgs), len(val_imgs)))

    print(f"\nKept {len(kept)} classes:")
    for name, ntr, nv in kept:
        print(f"  {name:48s} train={ntr:4d} val={nv:4d}")
    if dropped:
        print(f"\nDropped {len(dropped)} classes for too few images:")
        for name, n in dropped:
            print(f"  {name:48s} only {n} images")


if __name__ == "__main__":
    main()
```

Run:

```powershell
python tools/clean_and_split.py
```

The output is `data/processed/species_v1/{train,val}/<latin_slug>/*.jpg`. Note any dropped classes; if more than 5 species got dropped, raise the per-species fetch count or remove the species from the list.

### Step 2.5: Train

Create `src/train_classifier.py`:

```python
"""SeeGreen Phase 2: transfer-learning classifier for species crops.

Two-stage training:
  Stage A: freeze backbone, train head only.
  Stage B: unfreeze, fine-tune everything with a small lr.

Saves the best-val-accuracy checkpoint to --out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder


IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)


def build_loaders(data_root: Path, img_size: int, batch: int, workers: int):
    train_tfm = transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(IMNET_MEAN, IMNET_STD),
    ])
    val_tfm = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMNET_MEAN, IMNET_STD),
    ])
    train_ds = ImageFolder(data_root / "train", transform=train_tfm)
    val_ds = ImageFolder(data_root / "val", transform=val_tfm)
    return (
        DataLoader(train_ds, batch_size=batch, shuffle=True,
                   num_workers=workers, pin_memory=True),
        DataLoader(val_ds, batch_size=batch, shuffle=False,
                   num_workers=workers, pin_memory=True),
        train_ds.classes,
    )


def freeze_backbone(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = False
    for p in model.get_classifier().parameters():
        p.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = True


def run_epoch(model, loader, opt, loss_fn, device, train: bool):
    model.train(train)
    total = 0
    correct = 0
    correct3 = 0
    loss_sum = 0.0
    ctx = torch.enable_grad() if train else torch.inference_mode()
    with ctx:
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if train:
                opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            if train:
                loss.backward()
                opt.step()
            top3 = logits.topk(3, dim=1).indices
            correct += (logits.argmax(1) == y).sum().item()
            correct3 += (top3 == y.unsqueeze(1)).any(dim=1).sum().item()
            total += y.size(0)
            loss_sum += loss.item() * y.size(0)
    return loss_sum / total, correct / total, correct3 / total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed/species_v1"))
    ap.add_argument("--model", default="mobilenetv3_small_100")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--head-epochs", type=int, default=5)
    ap.add_argument("--full-epochs", type=int, default=20)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-full", type=float, default=1e-4)
    ap.add_argument("--out", type=Path, default=Path("models/species_classifier_v1.pt"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device = {device}")

    train_loader, val_loader, classes = build_loaders(
        args.data, args.img_size, args.batch, args.workers
    )
    print(f"classes = {len(classes)}")

    model = timm.create_model(args.model, pretrained=True, num_classes=len(classes))
    model.to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    args.out.parent.mkdir(parents=True, exist_ok=True)

    print("--- Stage A: head-only ---")
    freeze_backbone(model)
    head_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(head_params, lr=args.lr_head)
    for e in range(args.head_epochs):
        tl, t1, _ = run_epoch(model, train_loader, opt, loss_fn, device, train=True)
        vl, v1, v3 = run_epoch(model, val_loader, None, loss_fn, device, train=False)
        print(f"head e{e:02d} train_loss={tl:.3f} top1={t1:.3f} | val_loss={vl:.3f} top1={v1:.3f} top3={v3:.3f}")

    print("--- Stage B: full fine-tune ---")
    unfreeze_all(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_full, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.full_epochs)
    best_top1 = 0.0
    best_top3 = 0.0
    for e in range(args.full_epochs):
        tl, t1, _ = run_epoch(model, train_loader, opt, loss_fn, device, train=True)
        vl, v1, v3 = run_epoch(model, val_loader, None, loss_fn, device, train=False)
        sched.step()
        print(f"full e{e:02d} train_loss={tl:.3f} top1={t1:.3f} | val_loss={vl:.3f} top1={v1:.3f} top3={v3:.3f}")
        if v1 > best_top1:
            best_top1 = v1
            best_top3 = v3
            torch.save({
                "state_dict": model.state_dict(),
                "classes": classes,
                "model_name": args.model,
                "img_size": args.img_size,
            }, args.out)

    print(f"\nbest top-1 = {best_top1:.3f}, top-3 = {best_top3:.3f}")
    print(f"saved to {args.out}")
    summary = {
        "model": args.model,
        "img_size": args.img_size,
        "classes": classes,
        "best_top1": best_top1,
        "best_top3": best_top3,
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

Run:

```powershell
python src/train_classifier.py --model mobilenetv3_small_100 --batch 64
```

If you have a beefier GPU and want a small accuracy bump, try `--model efficientnet_b0` or `--model mobilenetv3_large_100`. EfficientNet-B0 typically lands ~3-5 percentage points higher at the cost of being ~2x slower on the Pi.

### Step 2.6: Evaluate honestly

Open `notebooks/classifier_eval.ipynb` (or just write a script) to:

1. Load the saved model and run inference on the validation set.
2. Compute and plot a confusion matrix (use scikit-learn's `ConfusionMatrixDisplay`).
3. List the 10 worst-confused class pairs.
4. Save 5 worst-predicted images per class to a `worst/` folder for eyeballing.

Sample script `tools/eval_classifier.py`:

```python
"""Evaluate the species classifier and produce a confusion matrix."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("models/species_classifier_v1.pt"))
    ap.add_argument("--data", type=Path, default=Path("data/processed/species_v1"))
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", type=Path, default=Path("runs/classifier_eval_v1"))
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    classes = ckpt["classes"]
    model = timm.create_model(ckpt["model_name"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    tfm = transforms.Compose([
        transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    val_ds = ImageFolder(args.data / "val", transform=tfm)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=4)

    all_y, all_p = [], []
    with torch.inference_mode():
        for x, y in val_loader:
            x = x.to(device)
            logits = model(x)
            all_p.extend(logits.argmax(1).cpu().tolist())
            all_y.extend(y.tolist())

    print(classification_report(all_y, all_p, target_names=classes, digits=3))

    fig, ax = plt.subplots(figsize=(20, 20))
    ConfusionMatrixDisplay.from_predictions(
        all_y, all_p, display_labels=classes, ax=ax,
        xticks_rotation="vertical", normalize="true", values_format=".1f",
        colorbar=False,
    )
    fig.tight_layout()
    fig.savefig(args.out / "confusion_matrix.png", dpi=120)
    print(f"saved confusion matrix to {args.out / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
```

Run:

```powershell
python tools/eval_classifier.py
```

Read the confusion matrix. Common findings:

- Insects within the same family confuse each other (`Lasius niger` vs `Formica rufa`). Acceptable.
- Birds in the same genus confuse each other (`Parus major` vs `Cyanistes caeruleus`). Add more data or accept top-3 metric.
- Anything outside its coarse class confusing into another (e.g. a bird matching a flower) is a sign of severe under-training or contaminated data; investigate.

### Step 2.7: Calibrate

Create `tools/calibrate.py`:

```python
"""Temperature-scaling calibration on the validation set.

Fits a single scalar T such that softmax(logits / T) is well-calibrated.
Saves calibrated checkpoint with key `temperature` added.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import timm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("models/species_classifier_v1.pt"))
    ap.add_argument("--data", type=Path, default=Path("data/processed/species_v1"))
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", type=Path,
                    default=Path("models/species_classifier_v1.calibrated.pt"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    classes = ckpt["classes"]
    model = timm.create_model(ckpt["model_name"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    tfm = transforms.Compose([
        transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    val_ds = ImageFolder(args.data / "val", transform=tfm)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=4)

    all_logits, all_y = [], []
    with torch.inference_mode():
        for x, y in val_loader:
            all_logits.append(model(x.to(device)).cpu())
            all_y.append(y)
    logits = torch.cat(all_logits)
    y = torch.cat(all_y)

    T = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.LBFGS([T], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / T.clamp(min=1e-3), y)
        loss.backward()
        return loss

    opt.step(closure)
    T_val = float(T.detach().clamp(min=1e-3).item())
    print(f"learned temperature T = {T_val:.3f}")

    ckpt["temperature"] = T_val
    torch.save(ckpt, args.out)
    print(f"saved calibrated checkpoint to {args.out}")


if __name__ == "__main__":
    main()
```

Run:

```powershell
python tools/calibrate.py
```

Inference at runtime then uses `softmax(logits / T)` instead of plain `softmax(logits)`. We will wire this into the Pi runtime in Phase 3.

### Step 2.8: Build species metadata

Create `data/species_metadata.json`. The runtime needs, per class, at minimum: common name, Latin name, coarse class, one-sentence fact. Generate a stub from `species_list.yaml`:

```python
# tools/build_metadata.py
import json
from pathlib import Path
import yaml

species = yaml.safe_load(Path("data/species_list.yaml").read_text())["species"]
classes = sorted({s["latin"].lower().replace(" ", "_") for s in species})

# Map slug back to entry
by_slug = {s["latin"].lower().replace(" ", "_"): s for s in species}

out = {}
for slug in classes:
    entry = by_slug[slug]
    out[slug] = {
        "common_name": entry["common"],
        "latin_name": entry["latin"],
        "coarse_class": entry["coarse"],
        "fact": "TODO: write a one-sentence fact.",
        "wikipedia_url": f"https://en.wikipedia.org/wiki/{entry['latin'].replace(' ', '_')}",
    }

Path("data/species_metadata.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
```

Then go through `species_metadata.json` and write a one-sentence fact for each species. This is hand-work; you can ask an AI for drafts and edit them. ~80 entries; budget 1-2 hours.

Tip: the trained model's `classes` field stores the slug list; use that as the source of truth for which entries the runtime needs. If you ever drop a species during training (because too few images), `species_metadata.json` should still contain it for documentation, but the runtime will only ever look up slugs in `classes`.

### Step 2.9: Smoke-test inference

Create `src/classify_crop.py`:

```python
"""Run the trained classifier on a single image file or webcam crop."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--ckpt", type=Path, default=Path("models/species_classifier_v1.calibrated.pt"))
    ap.add_argument("--meta", type=Path, default=Path("data/species_metadata.json"))
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    classes = ckpt["classes"]
    T = ckpt.get("temperature", 1.0)

    model = timm.create_model(ckpt["model_name"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    tfm = transforms.Compose([
        transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    img = Image.open(args.image).convert("RGB")
    x = tfm(img).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(x) / T
        probs = F.softmax(logits, dim=1).squeeze(0)

    topk = probs.topk(args.topk)
    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    print(f"\nPredictions for {args.image.name}:")
    for prob, idx in zip(topk.values.tolist(), topk.indices.tolist()):
        slug = classes[idx]
        m = meta.get(slug, {})
        common = m.get("common_name", "?")
        latin = m.get("latin_name", "?")
        fact = m.get("fact", "")
        print(f"  {prob:6.2%}  {common}  ({latin})")
        if fact and prob == topk.values[0]:
            print(f"          {fact}")


if __name__ == "__main__":
    main()
```

Test:

```powershell
python src/classify_crop.py path/to/some/test.jpg
```

Expected output: top-3 species with probabilities and a fact for the top hit.

### Step 2.10: Update model ledger and commit

Add to `models/MODELS.md`:

```markdown
| species_classifier_v1.calibrated.pt | 2 | mobilenetv3_small_100, FT on 80 species | 2026-MM-DD | top1=0.74 top3=0.91 T=1.18 | first usable classifier |
```

Commit:

```powershell
git add tools/ src/ data/species_list.yaml data/species_metadata.json models/MODELS.md requirements.txt
git commit -m "Phase 2: stage 2 species classifier v1, top1=<your number>"
git tag phase-2-v1
```

---

## 8. Acceptance Tests

- [ ] `data/species_list.yaml` exists with at least 60 species, each with `latin`, `common`, `coarse`.
- [ ] `tools/fetch_inat.py`, `tools/clean_and_split.py`, `tools/calibrate.py`, `tools/eval_classifier.py`, `tools/build_metadata.py` exist and run without error.
- [ ] `data/processed/species_v1/{train,val}/` exist with at least 60 class subfolders.
- [ ] `src/train_classifier.py` exists and produces `models/species_classifier_v1.pt`.
- [ ] Validation top-1 accuracy >= 0.70, top-3 >= 0.88.
- [ ] `models/species_classifier_v1.calibrated.pt` exists and includes a `temperature` field.
- [ ] `data/species_metadata.json` has a one-sentence fact for every species in the trained model's `classes`.
- [ ] `src/classify_crop.py` runs on at least one test image and prints sensible top-3 predictions with probabilities.
- [ ] `models/MODELS.md` is updated.
- [ ] `runs/classifier_eval_v1/confusion_matrix.png` saved and eyeballed.
- [ ] Phase 2 committed and tagged.

---

## 9. Common Pitfalls and Fixes

### `pyinaturalist` returns nothing for a species

- The Latin name might be misspelt or use an outdated synonym. Search <https://www.inaturalist.org/taxa> manually and use the exact "scientific name" shown there.
- Subspecies ranks (e.g. `Anas platyrhynchos platyrhynchos`) may not have many research-grade observations. Use the species rank.

### One species has only 30-50 images and gets dropped

- Lower `--min-per-class` to 25 or pick a more common species in the same genus.
- Some uncommon species (e.g. specific spiders) genuinely do not have enough images. Drop them.

### Training accuracy is 99% but val accuracy is 50%

Classic overfitting on too-small data. Fix order of operations:

1. Stronger augmentation: increase `RandomRotation` to 20, add `RandomGrayscale(p=0.05)`.
2. Larger weight decay: `weight_decay=5e-4`.
3. Fewer epochs: cosine schedule already helps; reduce `--full-epochs` to 12.
4. More data: the real fix.

### Top-1 is fine but top-3 barely better

Means the model is confidently wrong. Calibration helps the *probabilities* but not the *ordering*. The cause is usually data leakage (near-duplicates between train and val). Rerun `clean_and_split.py` (it deduplicates with a perceptual hash) and confirm dedup actually fired.

### The Pi cannot load the model

Premature worry; we will deal with it in Phase 3. If you want to be safe now, train with `--model mobilenetv3_small_100` (not `large` or EfficientNet-B0). It is the lightest option in the timm zoo that still hits decent accuracy.

### My GPU is too small for batch=64

Drop to 32 or 16. Lower batch size means more variance per step but does not change the converged accuracy by much.

### Network errors during fetch

iNaturalist API rate-limits at 60 requests/min. The script's `time.sleep(0.5)` keeps you under that. If you still get 429s, raise it to 1.0.

---

## 10. Definition of Done

When all acceptance tests pass and `models/species_classifier_v1.calibrated.pt` exists, Phase 2 is done. Move to Phase 3.

---

## 11. What's Next

Phase 3 takes both `models/seegreen_detector_v1.pt` (Phase 1) and `models/species_classifier_v1.calibrated.pt` (Phase 2) onto a Raspberry Pi 5 and gets them running together in a live loop. This is the phase where you stop training and start engineering on the device.
