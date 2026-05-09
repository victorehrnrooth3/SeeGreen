# Phase 4: Toy UX

> **Goal:** Turn the functional Phase 3 inference loop into a kids'-toy-grade interactive viewer with tap-to-classify, species cards, label smoothing, and visual polish.

This phase is mostly software craft on top of an already-working pipeline. The ML is fixed; the engineering is fixed; what changes is the experience.

---

## 1. Success Criteria

You can hand the Pi to a curious 8-year-old (or yourself, exhausted, after a nature walk) and:

- They see a live camera view with friendly, colourful boxes around things in nature, labelled with coarse class names ("insect", "flower", "bird").
- Labels do not flicker. New labels appear only after the box is stable for a moment.
- They tap any box. A species card slides in showing a hero crop, common name, Latin name, confidence, and one short fact. Optionally the device speaks the species name aloud or generates a short narrative.
- They tap a back arrow. They are returned to the live view.
- Boxes never overlap into a screenful of text; the device caps the visible labels at the most confident few.
- There is no smartphone-style swipe gesture, no Latin-only labels, and no Wikipedia-style wall of text.

---

## 2. Prerequisites

- Phase 3 complete: `inference_pi_threaded.py` runs at >=5 fps on your Pi.
- A touchscreen attached and confirmed working (a tap registers as a mouse click on Linux by default; you should see a mouse cursor move when you tap if `xdotool` or similar is installed).
- `data/species_metadata.json` populated with one-sentence facts.

---

## 3. Time Budget

1-2 weekends.

| Activity | Estimated time |
|---|---|
| Pick UI framework, install (4.4) | 30 min |
| Smoothing tracker (4.5) | 2-3 hours |
| Pygame draw loop (4.6) | 2-3 hours |
| Species card overlay (4.7) | 2-4 hours |
| Tap detection and routing (4.8) | 1-2 hours |
| Per-class colours and polish (4.9) | 1-2 hours |
| Optional: TTS (4.10) | 30 min |
| Optional: local LLM narrator (4.11) | 2-4 hours |
| Optional: scavenger hunt mode (4.12) | 2-3 hours |

---

## 4. What You'll Learn

- Pygame as a lightweight UI runtime on a Pi.
- A practical IoU-based detection tracker for label stabilisation.
- The difference between a "demo" and a "product" measured in tiny details (font choice, padding, smoothing, friendly colour palette).
- Optional but valuable: integrating a local LLM via Ollama for narrative generation.

---

## 5. Vibe-Codeability: ~85%

Almost all of the code in this phase is canonical pygame + Python and is happy to be vibe-coded. The work that requires you in the loop is the *taste* layer: deciding the colour palette, font sizes, padding, copy on the species card, and what feels good in your hand vs what feels like a debug overlay. There is no AI shortcut for "does this feel like a toy".

---

## 6. UI Framework Decision

We use **pygame**. Reasons:

- Lightweight (~10 MB install on the Pi).
- Hardware-accelerated SDL2 backend, fast on Pi 5.
- Simple, low-ceremony draw API. No Qt scene graph to learn.
- Touchscreen taps on Linux are reported as mouse-button events, which pygame handles natively. No touch-specific code needed.
- Stays out of your way for the kind of half-overlay UI we want.

If you have strong preferences for Qt or Kivy, that is fine. The code below is pygame-shaped but the architecture transfers.

---

## 7. Application Architecture

```
+--------------------------------------------------------------+
|                       app.py (main loop)                     |
|                                                              |
|  +----------------+   +----------------+   +--------------+  |
|  |  CameraThread  |   |   OnnxYolo     |   |  Classifier  |  |
|  |  (Phase 3)     |-->|   (Phase 3)    |-->|  (timm,      |  |
|  +----------------+   +----------------+   |   Phase 2)   |  |
|         |                    |             +--------------+  |
|         v                    v                    ^          |
|  +----------------+   +----------------+          |          |
|  | latest frame   |   | det -> Tracker |          |          |
|  +----------------+   +----------------+          |          |
|                              |                    |          |
|                              v                    |          |
|                       +----------------+   +--------------+  |
|                       |   Renderer     |<--|   Card UI    |  |
|                       |   (boxes,      |   |   (species,  |  |
|                       |   labels, fps) |   |    facts)    |  |
|                       +----------------+   +--------------+  |
|                              |                    ^          |
|                              v                    |          |
|                       +----------------+          |          |
|                       |  Tap router    |----------+          |
|                       +----------------+                     |
+--------------------------------------------------------------+
```

States:

- **LIVE**: render boxes and labels on top of camera frames. Listen for taps.
- **CARD**: render a single species card on top of a dimmed last-frame snapshot. Listen for back-arrow taps.

A simple state enum and dispatch is enough. No state library needed.

---

## 8. Step-by-Step

### Step 4.1: Install dependencies on the Pi

```bash
sudo apt install -y python3-pygame fonts-dejavu-core fonts-noto-color-emoji
source ~/projects/seegreen/.venv/bin/activate
pip install pygame
pip freeze > requirements.pi.txt
```

The system-installed fonts give pygame access to DejaVu (clean, readable) and Noto emoji. Both are useful.

### Step 4.2: Detection tracker

Create `src/pi/tracker.py`:

```python
"""Simple IoU-based detection tracker for temporal label smoothing.

Each track stores a class history; we report the rolling-mode class so a brief
misclassification on one frame does not flicker the label.
"""

from __future__ import annotations

import itertools
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


@dataclass
class Track:
    track_id: int
    xyxy: np.ndarray
    conf: float
    cls_history: deque[int] = field(default_factory=lambda: deque(maxlen=10))
    age: int = 0
    misses: int = 0
    confirmed: bool = False

    def stable_class(self) -> int:
        if not self.cls_history:
            return -1
        return Counter(self.cls_history).most_common(1)[0][0]


class Tracker:
    """Greedy IoU tracker. Tracks promote to 'confirmed' after `min_hits` hits."""

    def __init__(self, iou_thresh: float = 0.4, max_misses: int = 5,
                 min_hits: int = 3, max_tracks: int = 8):
        self.iou_thresh = iou_thresh
        self.max_misses = max_misses
        self.min_hits = min_hits
        self.max_tracks = max_tracks
        self.tracks: list[Track] = []
        self._ids = itertools.count(1)

    def update(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> list[Track]:
        # mark every existing track as a 'miss' until proven matched
        for t in self.tracks:
            t.misses += 1

        used = set()
        for i, (b, c, k) in enumerate(zip(xyxy, conf, cls)):
            best_j = -1
            best_iou = self.iou_thresh
            for j, t in enumerate(self.tracks):
                if j in used:
                    continue
                v = iou(b, t.xyxy)
                if v > best_iou:
                    best_iou = v
                    best_j = j
            if best_j >= 0:
                t = self.tracks[best_j]
                t.xyxy = b
                t.conf = float(c)
                t.cls_history.append(int(k))
                t.age += 1
                t.misses = 0
                if t.age >= self.min_hits:
                    t.confirmed = True
                used.add(best_j)
            else:
                t = Track(track_id=next(self._ids), xyxy=b.copy(), conf=float(c))
                t.cls_history.append(int(k))
                t.age = 1
                self.tracks.append(t)

        # prune dead tracks
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
        # cap visible tracks by confidence
        self.tracks.sort(key=lambda t: t.conf, reverse=True)
        if len(self.tracks) > self.max_tracks * 2:
            self.tracks = self.tracks[: self.max_tracks * 2]

        return [t for t in self.tracks if t.confirmed][: self.max_tracks]
```

### Step 4.3: Coarse-class palette and copy

Create `src/pi/style.py`:

```python
"""Visual constants for SeeGreen UI."""

from __future__ import annotations

# Friendly, distinct hues for each coarse class (R, G, B).
CLASS_COLORS = {
    "insect":            (255, 159,  64),  # orange
    "spider":            (231,  76,  60),  # red
    "bird":              (52, 152, 219),   # blue
    "mammal":            (155,  89, 182),  # purple
    "reptile_amphibian": (46, 204, 113),   # green
    "flower":            (236, 112, 200),  # pink
    "leaf":              (39, 174,  96),   # leaf green
    "fruit_or_seed":     (211,  84,   0),  # rust
    "mushroom":          (243, 156,  18),  # mushroom yellow
    "bark":              (149, 117, 88),   # bark brown
}

# Friendly labels for the live view (we keep coarse names short).
CLASS_DISPLAY = {
    "insect":            "insect",
    "spider":            "spider",
    "bird":              "bird",
    "mammal":            "mammal",
    "reptile_amphibian": "reptile",  # shortened
    "flower":            "flower",
    "leaf":              "leaf",
    "fruit_or_seed":     "fruit",
    "mushroom":          "mushroom",
    "bark":              "bark",
}

BG = (18, 22, 28)
FG = (240, 240, 240)
DIM = (90, 90, 100)
ACCENT = (255, 200, 80)
```

### Step 4.4: Species card

Create `src/pi/card.py`:

```python
"""Species card: full-screen overlay showing a hero crop, names, fact, and back arrow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import pygame

from style import ACCENT, BG, DIM, FG


@dataclass
class CardModel:
    crop_surface: pygame.Surface
    common_name: str
    latin_name: str
    coarse: str
    confidence: float
    fact: str
    alternates: Sequence[tuple[str, float]]  # list of (display_name, prob)
    narrative: str | None = None  # optional, populated by narrator


class Card:
    BACK_RECT = pygame.Rect(20, 20, 80, 80)

    def __init__(self, screen: pygame.Surface,
                 font_h1: pygame.font.Font,
                 font_h2: pygame.font.Font,
                 font_body: pygame.font.Font):
        self.screen = screen
        self.h1 = font_h1
        self.h2 = font_h2
        self.body = font_body

    def render(self, model: CardModel) -> None:
        sw, sh = self.screen.get_size()
        self.screen.fill(BG)
        # back arrow
        pygame.draw.rect(self.screen, DIM, self.BACK_RECT, border_radius=12)
        pygame.draw.polygon(self.screen, FG, [
            (self.BACK_RECT.x + 50, self.BACK_RECT.y + 20),
            (self.BACK_RECT.x + 24, self.BACK_RECT.y + 40),
            (self.BACK_RECT.x + 50, self.BACK_RECT.y + 60),
        ])

        # hero crop, scaled to fit ~45% of the height
        target_h = int(sh * 0.45)
        cw, ch = model.crop_surface.get_size()
        scale = target_h / ch
        target_w = int(cw * scale)
        if target_w > sw - 80:
            target_w = sw - 80
            scale = target_w / cw
            target_h = int(ch * scale)
        hero = pygame.transform.smoothscale(model.crop_surface, (target_w, target_h))
        hero_rect = hero.get_rect(midtop=(sw // 2, 110))
        self.screen.blit(hero, hero_rect)

        # text block beneath the hero
        y = hero_rect.bottom + 24

        common = self.h1.render(model.common_name, True, FG)
        self.screen.blit(common, common.get_rect(midtop=(sw // 2, y)))
        y += common.get_height() + 4

        latin = self.h2.render(model.latin_name, True, ACCENT)
        self.screen.blit(latin, latin.get_rect(midtop=(sw // 2, y)))
        y += latin.get_height() + 18

        fact_text = model.narrative if model.narrative else model.fact
        for line in self._wrap(fact_text, sw - 120, self.body):
            line_surf = self.body.render(line, True, FG)
            self.screen.blit(line_surf, line_surf.get_rect(midtop=(sw // 2, y)))
            y += line_surf.get_height() + 4

        y += 14
        conf_label = self.body.render(
            f"Confidence: {model.confidence:.0%}  ({model.coarse})", True, DIM
        )
        self.screen.blit(conf_label, conf_label.get_rect(midtop=(sw // 2, y)))
        y += conf_label.get_height() + 12

        if model.alternates:
            alt_label = self.body.render("Other possibilities:", True, DIM)
            self.screen.blit(alt_label, alt_label.get_rect(midtop=(sw // 2, y)))
            y += alt_label.get_height() + 4
            for name, prob in model.alternates:
                line = f"{name}  ({prob:.0%})"
                surf = self.body.render(line, True, DIM)
                self.screen.blit(surf, surf.get_rect(midtop=(sw // 2, y)))
                y += surf.get_height() + 2

    @staticmethod
    def _wrap(text: str, max_w: int, font: pygame.font.Font) -> list[str]:
        if not text:
            return [""]
        words = text.split()
        lines: list[str] = []
        cur = ""
        for w in words:
            trial = (cur + " " + w).strip()
            if font.size(trial)[0] <= max_w:
                cur = trial
            else:
                if cur:
                    lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines
```

### Step 4.5: Optional narrator

Create `src/pi/narrator.py`. This module provides a `narrate(species)` function that returns a short sentence. The default implementation is a no-op that returns `None`; the Ollama implementation is opt-in.

```python
"""Optional local LLM narrator. Returns None unless Ollama is configured."""

from __future__ import annotations

import os
import threading
from typing import Optional

try:
    import requests
except ImportError:
    requests = None  # type: ignore


OLLAMA_URL = os.environ.get("SEEGREEN_OLLAMA_URL", "")
OLLAMA_MODEL = os.environ.get("SEEGREEN_OLLAMA_MODEL", "gemma3:1b")

_lock = threading.Lock()
_cache: dict[str, str] = {}


def narrate_blocking(common: str, latin: str, fact: str) -> Optional[str]:
    if not OLLAMA_URL or requests is None:
        return None
    key = latin
    with _lock:
        if key in _cache:
            return _cache[key]
    prompt = (
        "You are a friendly nature guide for a curious child. In one or two short, "
        "warm sentences, share something delightful about this species. Avoid "
        "alarming or commercial content. Do not repeat the species name.\n\n"
        f"Species: {common} ({latin}). Known fact: {fact}\n\nResponse:"
    )
    try:
        r = requests.post(
            f"{OLLAMA_URL.rstrip('/')}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False,
                  "options": {"temperature": 0.7, "num_predict": 60}},
            timeout=10,
        )
        r.raise_for_status()
        text = (r.json().get("response") or "").strip()
        if text:
            with _lock:
                _cache[key] = text
            return text
    except Exception as e:
        print(f"narrator error: {e}")
    return None
```

To enable Ollama on the Pi (8GB recommended for this; 4GB will swap):

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull gemma3:1b   # ~800 MB, OK on 4 GB Pi
ollama serve &
export SEEGREEN_OLLAMA_URL=http://127.0.0.1:11434
export SEEGREEN_OLLAMA_MODEL=gemma3:1b
```

If `SEEGREEN_OLLAMA_URL` is unset, the narrator silently returns `None` and the species card falls back to the metadata fact.

### Step 4.6: Optional TTS

```bash
sudo apt install -y espeak-ng
```

Add a small helper `src/pi/tts.py`:

```python
"""Tiny TTS wrapper around espeak-ng. Speaks asynchronously, never blocks the UI."""

from __future__ import annotations

import shutil
import subprocess
import threading

_HAS_ESPEAK = shutil.which("espeak-ng") is not None


def speak(text: str) -> None:
    if not _HAS_ESPEAK or not text:
        return
    def run():
        try:
            subprocess.run(
                ["espeak-ng", "-s", "150", "-p", "40", text],
                check=False, timeout=10,
            )
        except Exception:
            pass
    threading.Thread(target=run, daemon=True).start()
```

### Step 4.7: Main app

Create `src/pi/app.py`. This file ties everything together: tracker, renderer, card, optional narrator, optional TTS.

```python
"""SeeGreen Phase 4: pygame-based interactive viewer.

States:
  LIVE: live preview with smoothed boxes and class labels.
  CARD: full-screen species card overlay; tap back arrow to return.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections import deque
from enum import Enum
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pygame
import timm
import torch
import torch.nn.functional as F
from picamera2 import Picamera2
from torchvision import transforms

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from inference_pi_onnx import OnnxYolo  # type: ignore
from tracker import Tracker, Track       # type: ignore
from style import (                      # type: ignore
    BG, FG, DIM, ACCENT, CLASS_COLORS, CLASS_DISPLAY,
)
from card import Card, CardModel         # type: ignore
from narrator import narrate_blocking    # type: ignore
from tts import speak                    # type: ignore


COARSE_NAMES = [
    "insect", "spider", "bird", "mammal", "reptile_amphibian",
    "flower", "leaf", "fruit_or_seed", "mushroom", "bark",
]

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"


class State(Enum):
    LIVE = 1
    CARD = 2


class CameraThread(threading.Thread):
    def __init__(self, picam: Picamera2):
        super().__init__(daemon=True)
        self.picam = picam
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._running = True

    def run(self) -> None:
        while self._running:
            f = self.picam.capture_array()
            with self._lock:
                self._frame = f

    def latest(self) -> np.ndarray | None:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self) -> None:
        self._running = False


def load_classifier(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = timm.create_model(
        ckpt["model_name"], pretrained=False, num_classes=len(ckpt["classes"])
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def make_classify_fn(classifier, cls_ckpt):
    classes = cls_ckpt["classes"]
    T = float(cls_ckpt.get("temperature", 1.0))
    img_size = int(cls_ckpt["img_size"])
    tfm = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    def classify(crop_bgr: np.ndarray):
        x = tfm(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)).unsqueeze(0)
        with torch.inference_mode():
            logits = classifier(x) / T
            probs = F.softmax(logits, dim=1).squeeze(0)
        top = probs.topk(min(3, len(classes)))
        return [(classes[int(i)], float(p)) for p, i in
                zip(top.values.tolist(), top.indices.tolist())]

    return classify


def render_live(screen: pygame.Surface, frame_bgr: np.ndarray, tracks: list[Track],
                font_label: pygame.font.Font, fps: float) -> None:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    surf = pygame.image.frombuffer(rgb.tobytes(), rgb.shape[1::-1], "RGB")
    sw, sh = screen.get_size()
    scaled = pygame.transform.smoothscale(surf, (sw, sh))
    screen.blit(scaled, (0, 0))

    fx = sw / frame_bgr.shape[1]
    fy = sh / frame_bgr.shape[0]
    for t in tracks:
        cls = t.stable_class()
        if cls < 0:
            continue
        name = COARSE_NAMES[cls]
        col = CLASS_COLORS.get(name, (255, 255, 255))
        x1, y1, x2, y2 = t.xyxy
        rect = pygame.Rect(int(x1 * fx), int(y1 * fy),
                           int((x2 - x1) * fx), int((y2 - y1) * fy))
        pygame.draw.rect(screen, col, rect, width=3, border_radius=8)
        label = f"{CLASS_DISPLAY.get(name, name)}  {t.conf:.0%}"
        text_surf = font_label.render(label, True, (20, 20, 20))
        bg_rect = pygame.Rect(rect.x, rect.y - text_surf.get_height() - 6,
                              text_surf.get_width() + 12, text_surf.get_height() + 6)
        bg_rect.clamp_ip(screen.get_rect())
        pygame.draw.rect(screen, col, bg_rect, border_radius=6)
        screen.blit(text_surf, (bg_rect.x + 6, bg_rect.y + 3))

    fps_surf = font_label.render(f"{fps:4.1f} fps", True, FG)
    pygame.draw.rect(screen, (0, 0, 0, 120),
                     pygame.Rect(sw - fps_surf.get_width() - 24, 12,
                                 fps_surf.get_width() + 16, fps_surf.get_height() + 8),
                     border_radius=6)
    screen.blit(fps_surf, (sw - fps_surf.get_width() - 16, 16))


def find_tap_track(tracks: list[Track], px: int, py: int,
                   src_size: tuple[int, int], screen_size: tuple[int, int]) -> Optional[Track]:
    sw, sh = screen_size
    src_w, src_h = src_size
    fx = sw / src_w
    fy = sh / src_h
    for t in sorted(tracks, key=lambda tt: tt.conf, reverse=True):
        x1, y1, x2, y2 = t.xyxy
        rect = pygame.Rect(int(x1 * fx), int(y1 * fy),
                           int((x2 - x1) * fx), int((y2 - y1) * fy))
        if rect.collidepoint(px, py):
            return t
    return None


def main() -> None:
    os.environ.setdefault("SDL_VIDEO_CENTERED", "1")
    pygame.init()
    pygame.mouse.set_visible(False)

    info = pygame.display.Info()
    screen = pygame.display.set_mode((info.current_w, info.current_h),
                                      pygame.FULLSCREEN)
    pygame.display.set_caption("SeeGreen")

    font_label = pygame.font.SysFont("DejaVu Sans", 22, bold=True)
    font_h1 = pygame.font.SysFont("DejaVu Sans", 56, bold=True)
    font_h2 = pygame.font.SysFont("DejaVu Sans", 30, italic=True)
    font_body = pygame.font.SysFont("DejaVu Sans", 24)

    detector = OnnxYolo(MODELS_DIR / "seegreen_detector_v1.onnx", imgsz=320, conf=0.4)
    classifier, cls_ckpt = load_classifier(MODELS_DIR / "species_classifier_v1.calibrated.pt")
    classify = make_classify_fn(classifier, cls_ckpt)
    metadata = json.loads((DATA_DIR / "species_metadata.json").read_text(encoding="utf-8"))

    tracker = Tracker(iou_thresh=0.4, max_misses=5, min_hits=3, max_tracks=8)

    picam = Picamera2()
    config = picam.create_preview_configuration(
        main={"size": (1280, 720), "format": "RGB888"}
    )
    picam.configure(config)
    picam.start()
    time.sleep(0.5)
    cam = CameraThread(picam)
    cam.start()

    card = Card(screen, font_h1, font_h2, font_body)
    state = State.LIVE
    current_card: CardModel | None = None
    current_tracks: list[Track] = []
    last_frame: np.ndarray | None = None
    fps_history: deque[float] = deque(maxlen=30)
    last_t = time.perf_counter()
    clock = pygame.time.Clock()

    try:
        while True:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    raise SystemExit
                if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_q, pygame.K_ESCAPE):
                    raise SystemExit
                if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                    if state is State.LIVE and last_frame is not None:
                        track = find_tap_track(
                            current_tracks, ev.pos[0], ev.pos[1],
                            (last_frame.shape[1], last_frame.shape[0]),
                            screen.get_size(),
                        )
                        if track is not None:
                            x1, y1, x2, y2 = track.xyxy.astype(int)
                            x1, y1 = max(0, x1), max(0, y1)
                            crop = last_frame[y1:y2, x1:x2]
                            if crop.size > 0:
                                top3 = classify(crop)
                                slug, prob = top3[0]
                                m = metadata.get(slug, {})
                                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                                crop_surf = pygame.image.frombuffer(
                                    crop_rgb.tobytes(), crop_rgb.shape[1::-1], "RGB"
                                )
                                alternates = [
                                    (metadata.get(s, {}).get("common_name", s), p)
                                    for s, p in top3[1:]
                                ]
                                coarse_idx = track.stable_class()
                                coarse_name = COARSE_NAMES[coarse_idx] if coarse_idx >= 0 else "?"
                                current_card = CardModel(
                                    crop_surface=crop_surf,
                                    common_name=m.get("common_name", slug),
                                    latin_name=m.get("latin_name", "?"),
                                    coarse=coarse_name,
                                    confidence=prob,
                                    fact=m.get("fact", ""),
                                    alternates=alternates,
                                    narrative=None,
                                )
                                speak(m.get("common_name", slug))
                                # async narrator
                                def fill_narrative(card_ref):
                                    text = narrate_blocking(
                                        card_ref.common_name,
                                        card_ref.latin_name,
                                        card_ref.fact,
                                    )
                                    if text:
                                        card_ref.narrative = text
                                threading.Thread(
                                    target=fill_narrative, args=(current_card,), daemon=True
                                ).start()
                                state = State.CARD
                    elif state is State.CARD:
                        if Card.BACK_RECT.collidepoint(ev.pos):
                            state = State.LIVE
                            current_card = None

            if state is State.LIVE:
                rgb = cam.latest()
                if rgb is not None:
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    last_frame = bgr
                    xyxy, conf, cls = detector.predict(bgr)
                    keep = OnnxYolo.nms(xyxy, conf)
                    xyxy, conf, cls = xyxy[keep], conf[keep], cls[keep]
                    current_tracks = tracker.update(xyxy, conf, cls)
                    now = time.perf_counter()
                    fps_history.append(1.0 / max(now - last_t, 1e-6))
                    last_t = now
                    fps = sum(fps_history) / len(fps_history)
                    render_live(screen, bgr, current_tracks, font_label, fps)
            else:
                if current_card is not None:
                    card.render(current_card)

            pygame.display.flip()
            clock.tick(60)
    finally:
        cam.stop()
        cam.join(timeout=1.0)
        picam.stop()
        pygame.quit()


if __name__ == "__main__":
    main()
```

Run:

```bash
cd ~/projects/seegreen
source .venv/bin/activate
python src/pi/app.py
```

You should see a fullscreen live view with friendly coloured boxes. Tap one. The species card should appear. Tap the back arrow to return.

### Step 4.8: Polish pass

Iterate on the visual feel. Things to tune by hand:

- **Box stroke width and corner radius** in `render_live`. Thicker for kids; thinner for adult use.
- **Label background alpha**. The current design uses solid class colour; you could try translucent (requires `pygame.SRCALPHA` surface).
- **Font sizes** in `app.py`. Bump `font_h1` to 64 for very young children.
- **`min_hits` in `Tracker`** controls how long a label has to be stable before it appears. Try 2 (snappier) or 4 (calmer).
- **`max_tracks`** caps clutter. 6 is usually enough.
- **Top-3 alternates** on the card: drop them if they confuse young users, keep them for older.

Add the polish notes to `data/UX_NOTES.md` so changes are remembered.

### Step 4.9: Optional scavenger-hunt mode

Stretch idea for v1.1, kept here so the main app does not bloat:

- A `mode` button in the corner toggles between **Discover** (default) and **Quest**.
- In Quest mode, the device picks a random species from the metadata and shows a translucent silhouette / hint at the top: "Find an insect". When the user taps a matching coarse-class box, badge achievement.
- Stores discovered species in `data/journal.json`.

Implementation hooks: a small `Mode` state, an extra header surface in `render_live`, and a `journal.py` module with `discovered_species()` / `record_discovery()`.

### Step 4.10: Autostart on boot (revisit Phase 3)

Update the systemd service from Phase 3 to point at `src/pi/app.py` instead of `inference_pi_threaded.py`. Ensure `SEEGREEN_OLLAMA_URL` is exported in the service if Ollama is enabled.

```ini
[Service]
Environment=DISPLAY=:0
Environment=SEEGREEN_OLLAMA_URL=http://127.0.0.1:11434
Environment=SEEGREEN_OLLAMA_MODEL=gemma3:1b
ExecStart=/home/seegreen/projects/seegreen/.venv/bin/python /home/seegreen/projects/seegreen/src/pi/app.py
```

### Step 4.11: Commit

```bash
git add src/pi/ data/UX_NOTES.md requirements.pi.txt
git commit -m "Phase 4: pygame UX with smoothing, species cards, optional narrator/TTS"
git tag phase-4-v1
```

---

## 9. Acceptance Tests

- [ ] `python src/pi/app.py` launches in fullscreen on the Pi screen.
- [ ] Live boxes have per-class colours and friendly labels.
- [ ] Labels appear only after a box has been stable for `min_hits` frames; flicker is gone.
- [ ] No more than `max_tracks` boxes are shown at once even in cluttered scenes.
- [ ] Tapping a box opens a species card within 1 second.
- [ ] Card shows: hero crop, common name, Latin name, confidence, coarse class, fact, top-3 alternates.
- [ ] Tapping back arrow returns to live view.
- [ ] Pressing `q` or `Escape` exits cleanly.
- [ ] Optional: TTS speaks the common name when a card opens.
- [ ] Optional: Ollama narrative replaces the default fact within ~5 seconds when configured.
- [ ] Phase 4 committed and tagged.

---

## 10. Common Pitfalls and Fixes

### `pygame.image.frombuffer` shape mismatch

The `RGB888` format from picamera2 is already RGB byte-order. If you accidentally call `cv2.cvtColor(...COLOR_BGR2RGB)` twice, colours will look wrong. The code above carefully passes BGR to OpenCV and converts to RGB only when handing to pygame.

### Tap registers in the wrong place

The display is fullscreen-scaled while the camera frame is 1280x720; coordinate mapping is via `fx, fy = sw/src_w, sh/src_h`. If your taps land off, double-check that the screen size from `pygame.display.Info()` matches the actual screen (some DSI screens with rotation report differently). If using a rotated screen, set `display_rotate=...` in `/boot/firmware/config.txt`.

### Touchscreen taps do not arrive

- Some DSI touchscreens need `dtoverlay` lines in `/boot/firmware/config.txt`. Check the screen vendor's setup guide.
- Test outside the app: open a desktop environment and try tapping menu items. If those do not work, the OS does not see the touchscreen yet; the app cannot fix that.

### FPS drops noticeably after adding pygame

Pygame draw is cheap but not free. Two cheap fixes:

- Use `convert()` on surfaces created from frombuffer when reusing.
- Reduce `imgsz` of the detector to 256 to keep CPU headroom for rendering.

### Card text overflows the screen on small displays

The wrap function fits to `sw - 120`. On a 4.3" screen at 800x480, that is fine for the body but `font_h1=56` may be too tall. Reduce to 40 and `font_h2` to 24 on small screens (detect via `info.current_w`).

### Ollama makes the Pi swap

You ran out of RAM. Either move to an 8GB Pi 5, choose a smaller model (`gemma3:1b` is ~800 MB), or disable Ollama by leaving `SEEGREEN_OLLAMA_URL` unset.

### Audio output but no sound

- HDMI audio: should be auto. Check `pactl list short sinks`.
- 3.5mm jack: needs `dtparam=audio=on` in `/boot/firmware/config.txt`.
- Test with a system sound: `aplay /usr/share/sounds/alsa/Front_Center.wav`.

### Crashes on `pygame.font.SysFont`

If the requested font is missing, pygame falls back silently to a default but logs a warning. Install fonts:

```bash
sudo apt install -y fonts-dejavu-core
```

### "Pure white window then crash"

Probably a mismatch between SDL video driver and the window manager. Force a driver explicitly:

```bash
SDL_VIDEODRIVER=kmsdrm python src/pi/app.py
```

Or `SDL_VIDEODRIVER=x11` if running under the desktop environment.

---

## 11. Definition of Done

When all acceptance tests pass and you (or your tester) describes the experience as "feels like a toy" rather than "feels like a debug viewer", Phase 4 is done.

---

## 12. What's Next

Phase 5 is the iteration phase: take SeeGreen on real walks, log every failure mode, and feed those notes back into Phase 1 (more / better data) or Phase 4 (UX adjustments). Phase 5 never really ends; it is the loop that turns a prototype into something you actually want to carry around.
