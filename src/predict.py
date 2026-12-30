"""Inference helpers shared by evaluate.py, the CLI and the Streamlit app.

CLI:
    python src/predict.py path/to/leaf.jpg [--topk 3] [--gradcam out.png] [--model models/best_model.pt]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import BEST_MODEL_PATH, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, RECOMMENDATIONS_JSON  # noqa: E402
from src.gradcam import GradCAM, overlay_heatmap  # noqa: E402
from src.models import build_model  # noqa: E402


def load_bundle(model_path: Path | str = BEST_MODEL_PATH, device: str | torch.device = "cpu"):
    """Load checkpoint -> (model in eval mode, info dict)."""
    ckpt = torch.load(str(model_path), map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    model = build_model(arch, num_classes=ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    if isinstance(device, str):
        device = torch.device(device)
    model.to(device)
    info = {
        "arch": arch,
        "classes": ckpt["classes"],
        "num_classes": ckpt["num_classes"],
        "img_size": ckpt.get("img_size", IMG_SIZE),
        "mean": ckpt.get("mean", IMAGENET_MEAN),
        "std": ckpt.get("std", IMAGENET_STD),
        "val_acc": ckpt.get("val_acc"),
    }
    return model, info


def pil_to_tensor(pil_image: Image.Image, img_size: int = IMG_SIZE,
                  mean=IMAGENET_MEAN, std=IMAGENET_STD) -> torch.Tensor:
    """Resize to 224, scale to 0-1, apply ImageNet mean/std. Returns (1,3,H,W)."""
    tf = v2.Compose(
        [
            v2.Resize((img_size, img_size)),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=list(mean), std=list(std)),
        ]
    )
    return tf(pil_image.convert("RGB")).unsqueeze(0)


@torch.no_grad()
def predict_tensor(model, tensor: torch.Tensor, classes: list[str], topk: int = 3):
    device = next(model.parameters()).device
    logits = model(tensor.to(device))
    probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    order = np.argsort(probs)[::-1][:topk]
    top = [{"class": classes[int(i)], "prob": float(probs[int(i)])} for i in order]
    return {
        "class": classes[int(order[0])],
        "class_idx": int(order[0]),
        "confidence": float(probs[int(order[0])]),
        "topk": top,
    }


def predict_image(model, info: dict, pil_image: Image.Image, topk: int = 3,
                  with_gradcam: bool = True, explain_class_idx: int | None = None):
    """Full pipeline: preprocess -> predict -> Grad-CAM -> overlay."""
    tensor = pil_to_tensor(pil_image, info["img_size"], info["mean"], info["std"])
    result = predict_tensor(model, tensor, info["classes"], topk=topk)
    if with_gradcam:
        cam_obj = GradCAM(model, info["arch"])
        try:
            idx = result["class_idx"] if explain_class_idx is None else explain_class_idx
            cam = cam_obj(tensor, class_idx=idx)
        finally:
            cam_obj.remove()
        result["cam"] = cam
        result["overlay"] = overlay_heatmap(pil_image, cam)
    return result


def load_recommendations(path: Path | str = RECOMMENDATIONS_JSON) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default=str(BEST_MODEL_PATH))
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--gradcam", default=None, help="path to save Grad-CAM overlay")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model, info = load_bundle(args.model, device=args.device)
    img = Image.open(args.image)
    with torch.enable_grad():
        res = predict_image(model, info, img, topk=args.topk, with_gradcam=bool(args.gradcam))
    print(f"Prediction : {res['class']}")
    print(f"Confidence : {res['confidence']*100:.2f}%")
    print("Top-k      :")
    for t in res["topk"]:
        print(f"  {t['prob']*100:5.2f}%  {t['class']}")
    if args.gradcam:
        Image.fromarray(res["overlay"]).save(args.gradcam)
        print("Grad-CAM   :", args.gradcam)


if __name__ == "__main__":
    main()
