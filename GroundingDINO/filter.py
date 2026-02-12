#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
filter_with_groundingdino.py

Purpose:
  Batch-filter already-downloaded images with official GroundingDINO (no mmdet),
  reproducing the author's "keep image if top-1 score > threshold, and record top-1 bbox".

Output:
  annotations.json like:
  {
    "images": [
      {
        "image_name": "xxx.jpg",
        "url": "",
        "category": "knife",
        "super_category": "knife",
        "bbox_xyxy": [x1, y1, x2, y2],
        "score": 0.87321
      },
      ...
    ]
  }

Notes:
  - GroundingDINO suggests separating category names with '.' in the prompt. :contentReference[oaicite:0]{index=0}
  - We use the same core logic as demo/inference_on_a_image.py:
      score_per_query = sigmoid(pred_logits).max(dim=1)
      keep if max(score_per_query) > BOX_THRESHOLD
      bbox is pred_boxes (cxcywh, normalized) -> pixel xyxy
"""

import os
import json
import shutil
from typing import List, Tuple

import torch
from PIL import Image

import groundingdino.datasets.transforms as T
from groundingdino.models import build_model
from groundingdino.util.slconfig import SLConfig
from groundingdino.util.utils import clean_state_dict


# =========================
# User parameters (edit here)
# =========================
CATEGORY = "Hammer"
TEXT_PROMPT = "hammer ."          # keep the dot; suggested by official docs :contentReference[oaicite:1]{index=1}

# Filtering strength (author used 0.5 in mmdet pred_score_thr; we align to box_threshold here)
BOX_THRESHOLD = 0.5

# Model paths (adjust to your repo)
MODEL_CONFIG_PATH = "groundingdino/config/GroundingDINO_SwinT_OGC.py"
MODEL_CHECKPOINT_PATH = "weights/groundingdino_swint_ogc.pth"

# Input/Output
IMAGES_DIR = f"download_google_{CATEGORY}"              # directory containing already-downloaded images
OUT_DIR = f"dino_filtered_{CATEGORY}"
ANNOT_JSON_NAME = "annotations.json"

# Optional: copy kept images to a subfolder under OUT_DIR
COPY_KEPT_IMAGES = True
KEPT_SUBDIR_NAME = "imgs"

# Runtime
DEVICE = "cuda"                  # "cuda" or "cpu"
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
# =========================


def load_image_for_model(image_path: str) -> Tuple[Image.Image, torch.Tensor]:
    """Load image and apply GroundingDINO demo transforms."""
    image_pil = Image.open(image_path).convert("RGB")
    transform = T.Compose(
        [
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    image_tensor, _ = transform(image_pil, None)  # 3,h,w
    return image_pil, image_tensor


def load_model(config_path: str, ckpt_path: str, device: str) -> torch.nn.Module:
    args = SLConfig.fromfile(config_path)
    args.device = device
    model = build_model(args)

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=False)

    model.eval()
    model.to(device)
    return model


def caption_normalize(text_prompt: str) -> str:
    cap = text_prompt.lower().strip()
    if not cap.endswith("."):
        cap = cap + "."
    return cap


def cxcywh_norm_to_xyxy_pixel(box_cxcywh_norm: torch.Tensor, W: int, H: int) -> List[float]:
    """
    box: (4,) normalized cxcywh
    return: [x1,y1,x2,y2] in pixel coords (float)
    """
    cx, cy, bw, bh = box_cxcywh_norm.tolist()
    x1 = (cx - bw / 2.0) * W
    y1 = (cy - bh / 2.0) * H
    x2 = (cx + bw / 2.0) * W
    y2 = (cy + bh / 2.0) * H
    # clamp
    x1 = max(0.0, min(float(W), x1))
    y1 = max(0.0, min(float(H), y1))
    x2 = max(0.0, min(float(W), x2))
    y2 = max(0.0, min(float(H), y2))
    return [x1, y1, x2, y2]


@torch.no_grad()
def infer_top1(model: torch.nn.Module, image_tensor: torch.Tensor, text_prompt: str, device: str) -> Tuple[float, torch.Tensor]:
    """
    Return:
      best_score (float),
      best_box (Tensor shape (4,) normalized cxcywh)

    Scoring logic:
      logits = sigmoid(pred_logits)[0]  # (nq, 256)
      score_per_query = logits.max(dim=1)[0]  # (nq,)
      best = max(score_per_query)
    """
    caption = caption_normalize(text_prompt)
    image_tensor = image_tensor.to(device)

    outputs = model(image_tensor[None], captions=[caption])
    logits = outputs["pred_logits"].sigmoid()[0]  # (nq, 256)
    boxes = outputs["pred_boxes"][0]              # (nq, 4) normalized cxcywh

    score_per_query = logits.max(dim=1)[0]        # (nq,)
    best_idx = int(torch.argmax(score_per_query).item())
    best_score = float(score_per_query[best_idx].item())
    best_box = boxes[best_idx].detach().cpu()
    return best_score, best_box


def list_images(images_dir: str) -> List[str]:
    paths = []
    for name in sorted(os.listdir(images_dir)):
        if name.lower().endswith(EXTS):
            paths.append(os.path.join(images_dir, name))
    return paths


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    ann_path = os.path.join(OUT_DIR, ANNOT_JSON_NAME)

    kept_dir = None
    if COPY_KEPT_IMAGES:
        kept_dir = os.path.join(OUT_DIR, KEPT_SUBDIR_NAME)
        os.makedirs(kept_dir, exist_ok=True)

    model = load_model(MODEL_CONFIG_PATH, MODEL_CHECKPOINT_PATH, DEVICE)

    records = {"images": []}

    img_paths = list_images(IMAGES_DIR)
    if not img_paths:
        raise RuntimeError(f"No images found in {IMAGES_DIR} with extensions {EXTS}")

    n_total = 0
    n_kept = 0

    for p in img_paths:
        n_total += 1
        base = os.path.basename(p)

        try:
            image_pil, image_tensor = load_image_for_model(p)
            W, H = image_pil.size

            score, box_cxcywh_norm = infer_top1(model, image_tensor, TEXT_PROMPT, DEVICE)

            if score <= BOX_THRESHOLD:
                # filtered out
                continue

            bbox_xyxy = cxcywh_norm_to_xyxy_pixel(box_cxcywh_norm, W=W, H=H)

            rec = {
                "image_name": base,
                "url": "",
                "category": CATEGORY,
                "super_category": CATEGORY,
                "bbox_xyxy": bbox_xyxy,
                "score": score,
            }
            records["images"].append(rec)
            n_kept += 1

            if kept_dir is not None:
                shutil.copy2(p, os.path.join(kept_dir, base))

        except Exception as e:
            # skip corrupted/problematic image
            print(f"[WARN] skip {base}: {repr(e)}")

        if n_total % 50 == 0:
            print(f"[PROGRESS] processed={n_total}, kept={n_kept}")

    with open(ann_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)

    print(f"[DONE] processed={n_total}, kept={n_kept}")
    print(f"[DONE] annotations -> {ann_path}")
    if kept_dir is not None:
        print(f"[DONE] kept images -> {kept_dir}")


if __name__ == "__main__":
    main()
