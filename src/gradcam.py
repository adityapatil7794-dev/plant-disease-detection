"""Grad-CAM (Selvaraju et al., 2017) implemented from scratch with hooks.

Works for baseline_cnn, efficientnet_b0 and resnet50. Returns a 2-D heatmap
normalised to [0, 1] at the model's input resolution.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def grad_cam_target_layer(model: nn.Module, arch: str) -> nn.Module:
    if arch == "efficientnet_b0":
        return model.features[-1]
    if arch == "resnet50":
        return model.layer4[-1]
    if arch == "baseline_cnn":
        return model.features[-2]
    raise ValueError(f"Unsupported architecture for Grad-CAM: {arch}")


class GradCAM:
    """Computes class activation maps for a single image tensor (1, 3, H, W)."""

    def __init__(self, model: nn.Module, arch: str):
        self.model = model
        self.arch = arch
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        layer = grad_cam_target_layer(model, arch)
        # Use register_forward_hook and register_backward_hook (legacy) to avoid
        # issues with in-place ReLU in baseline_cnn
        self._fwd = layer.register_forward_hook(self._forward_hook)
        self._bwd = layer.register_backward_hook(self._backward_hook)

    def _forward_hook(self, _module, _inp, out):
        # Detach and clone to completely separate from computation graph
        self._activations = out.detach().clone()

    def _backward_hook(self, _module, _grad_in, grad_out):
        # Detach and clone to completely separate from computation graph
        self._gradients = grad_out[0].detach().clone()

    def remove(self):
        self._fwd.remove()
        self._bwd.remove()

    def __call__(self, input_tensor: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        """input_tensor: (1, 3, H, W) already normalised. Returns HxW float32 map."""
        with torch.enable_grad():
            return self._compute(input_tensor, class_idx)

    def _compute(self, input_tensor: torch.Tensor, class_idx: int | None) -> np.ndarray:
        model = self.model
        was_training = model.training
        model.eval()
        device = next(model.parameters()).device
        x = input_tensor.to(device).clone().requires_grad_(True)

        logits = model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        model.zero_grad(set_to_none=True)
        score = logits[0, class_idx]
        score.backward()

        acts = self._activations.detach().clone()  # Clone to avoid in-place issues
        grads = self._gradients.detach().clone()  # Clone to avoid in-place issues
        weights = grads.mean(dim=(2, 3), keepdim=True)  # global average pooling
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True), inplace=False)  # (1, 1, h, w)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        cam = cam - cam.min()
        denom = cam.max()
        if denom > 1e-8:
            cam = cam / denom
        else:
            cam = np.zeros_like(cam)
        if was_training:
            model.train()
        return cam.astype(np.float32)


def overlay_heatmap(pil_image, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a jet-coloured heatmap over the original RGB image. Returns RGB uint8."""
    rgb = np.asarray(pil_image.convert("RGB").resize((cam.shape[1], cam.shape[0])))
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = (1 - alpha) * rgb.astype(np.float32) + alpha * heat.astype(np.float32)
    return np.clip(overlay, 0, 255).astype(np.uint8)
