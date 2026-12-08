"""Image overlay writer: each source image with its predictions drawn on it.

Source: common knowledge

Description:
  The vision render of ``teia infer --render``. Wired ``in: [item.<image path>, capture.* atoms...,
  meta.class_names]``: the first input is the per-item source image path, then any of the atoms below,
  recognized by their key suffix, all in fractions of the original image:

  - ``.boxes`` ``[N, 4]`` ``cxcywh`` (``[N, 5]`` with an angle in radians draws a rotated box);
  - ``.polys`` ``N`` polygons ``[K, 2]`` ``xy``; ``.keypoints`` ``[N, K, D]`` ``(x, y, ...)``;
  - ``.category`` and ``.score`` caption each instance; instances under ``score_min`` are not drawn;
  - ``.label`` (classification) captions the image; ``.mask`` ``[H, W]`` class ids tints it.

  Each image is written as PNG at its path relative to the sources' common folder, under ``dst``.
"""

from __future__ import annotations

import colorsys
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from teia.base.data import Writer


def _color(index: int) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb((index * 0.618034) % 1.0, 0.85, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


class OverlayWriter(Writer):
    """``(item.<image path>, capture.* atoms[, meta.class_names]) → dst/<relative path>.png``."""

    def __init__(self, *, score_min: float = 0.25, mask_alpha: float = 0.45) -> None:
        self.score_min = float(score_min)
        self.mask_alpha = float(mask_alpha)

    def __call__(self, paths: Any, *inputs: Any, dst: Path) -> list[Path]:
        from PIL import Image, ImageDraw

        named = dict(zip(self.in_key[1:], inputs))
        names = [str(name) for name in named.pop("meta.class_names", [])]
        atoms = {key.rsplit(".", 1)[-1]: value for key, value in named.items()}
        sources = [Path(str(p)) for p in paths]
        root = Path(os.path.commonpath([p.parent for p in sources]))
        written: list[Path] = []
        for i, src in enumerate(sources):
            image = Image.open(src).convert("RGB")
            W, H = image.size
            if "mask" in atoms:
                mask = np.asarray(atoms["mask"][i])
                tint = np.array([_color(int(c)) if c else (0, 0, 0) for c in range(int(mask.max()) + 1)], dtype=np.uint8)[mask]
                blend = Image.fromarray(tint).resize((W, H), Image.NEAREST)
                image = Image.composite(Image.blend(image, blend, self.mask_alpha), image, blend.convert("L").point(lambda v: 255 if v else 0))
            draw = ImageDraw.Draw(image)
            if "label" in atoms:
                label = int(atoms["label"][i])
                draw.text((4, 4), names[label] if names else str(label), fill=_color(label))
            scores = atoms.get("score", [[]] * len(sources))[i]
            categories = atoms.get("category", [[]] * len(sources))[i]
            keep = [j for j, s in enumerate(scores) if s >= self.score_min] if len(scores) else None
            for j, box in enumerate(atoms.get("boxes", [[]] * len(sources))[i]):
                if keep is not None and j not in keep:
                    continue
                color = _color(int(categories[j])) if len(categories) else _color(0)
                cx, cy, w, h = box[0] * W, box[1] * H, box[2] * W, box[3] * H
                angle = box[4] if len(box) > 4 else 0.0
                cos, sin = math.cos(angle), math.sin(angle)
                corners = [(cx + dx * cos - dy * sin, cy + dx * sin + dy * cos) for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]
                draw.polygon(corners, outline=color)
                if len(categories):
                    name = names[int(categories[j])] if names else str(int(categories[j]))
                    draw.text(corners[0], f"{name} {scores[j]:.2f}" if len(scores) else name, fill=color)
            for j, poly in enumerate(atoms.get("polys", [[]] * len(sources))[i]):
                if (keep is None or j in keep) and len(poly) > 2:
                    draw.polygon([(x * W, y * H) for x, y in poly], outline=_color(int(categories[j])) if len(categories) else _color(0))
            for j, points in enumerate(atoms.get("keypoints", [[]] * len(sources))[i]):
                if keep is None or j in keep:
                    for x, y, *_ in points:
                        draw.ellipse((x * W - 2, y * H - 2, x * W + 2, y * H + 2), fill=_color(j))
            target = Path(dst) / src.relative_to(root).with_suffix(".png")
            target.parent.mkdir(parents=True, exist_ok=True)
            image.save(target)
            written.append(target)
        return written


__all__ = ["OverlayWriter"]
