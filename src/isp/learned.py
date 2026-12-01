"""Residual DnCNN for Part B: train on synthetic PG noise, run on real pairs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# Lecture 11 used depth=10 / 48 ch (gray). Part B: same depth/width, RGB.
DEFAULT_DEPTH = 10
DEFAULT_CHANNELS = 48


def torch_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_denoiser(
    in_channels: int = 3,
    depth: int = DEFAULT_DEPTH,
    channels: int = DEFAULT_CHANNELS,
):
    """Lecture 11 residual stack, extended to RGB (depth 10, 48 ch → RF 21)."""
    import torch.nn as nn

    class ResidualDnCNN(nn.Module):
        def __init__(self):
            super().__init__()
            layers = [
                nn.Conv2d(in_channels, channels, 3, padding=1),
                nn.ReLU(inplace=True),
            ]
            for _ in range(depth - 2):
                layers += [
                    nn.Conv2d(channels, channels, 3, padding=1),
                    nn.ReLU(inplace=True),
                ]
            layers += [nn.Conv2d(channels, in_channels, 3, padding=1)]
            self.body = nn.Sequential(*layers)
            self.depth = depth
            self.channels = channels

        def forward(self, y):
            return y - self.body(y)

    return ResidualDnCNN()


def count_parameters(net) -> int:
    return int(sum(p.numel() for p in net.parameters()))


def synthetic_train_pair(
    mosaic_dn: np.ndarray,
    cal,
    *,
    iso: float,
    r0: int,
    c0: int,
    patch: int = 64,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One supervised pair: mosaic PG noise, then shared ISP to linear RGB.

    Noise is added in raw DN on a CFA-aligned crop. Clean and noisy mosaics both
    go through ``mosaic_to_linear_rgb`` at the same ``origin``, matching eval.
    Returns (noisy_rgb, clean_rgb) as float32 HxWx3 in [0, 1].
    """
    from isp.linear_rgb import mosaic_to_linear_rgb
    from isp.noise import add_poisson_gaussian_dn

    rng = rng or np.random.default_rng()
    # CFA phase must stay RGGB: even origin, even size.
    r0 = int(r0) - int(r0) % 2
    c0 = int(c0) - int(c0) % 2
    patch = int(patch) - int(patch) % 2
    crop = np.asarray(mosaic_dn[r0 : r0 + patch, c0 : c0 + patch], dtype=np.float64)
    if crop.shape[0] < patch or crop.shape[1] < patch:
        raise ValueError(f"crop {crop.shape} smaller than patch {patch}")

    noisy_dn = add_poisson_gaussian_dn(
        crop,
        gain_dn_per_e=cal.conversion_gain_dn_per_e,
        read_noise_e=cal.read_noise_e,
        white_dn=cal.white_level_dn,
        black_dn=cal.black_level_dn,
        iso=iso,
        rng=rng,
    )
    origin = (r0, c0)
    clean_rgb = mosaic_to_linear_rgb(crop, cal, origin=origin)
    noisy_rgb = mosaic_to_linear_rgb(noisy_dn, cal, origin=origin)
    return noisy_rgb.astype(np.float32), clean_rgb.astype(np.float32)


def train_denoiser(
    clean_bank: list[dict[str, Any]],
    cal,
    *,
    train_isos: list[float] | None = None,
    n_steps: int = 2000,
    batch: int = 16,
    patch: int = 64,
    lr: float = 1e-3,
    seed: int = 0,
    device=None,
    log_every: int = 200,
) -> tuple[object, list[float]]:
    """Train on mosaic-domain PG pairs rendered through the eval ISP path.

    Each ``clean_bank`` entry is ``{"mosaic": DN array, "name": str, "min_iso": float}``.
    Sources with ``min_iso`` > 0 (e.g. single-frame foliage) are skipped at lower ISO.
    """
    import torch

    train_isos = [float(x) for x in (train_isos or [400.0, 1600.0, 6400.0])]
    device = device or torch_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    net = make_denoiser(in_channels=3).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    losses: list[float] = []
    net.train()
    patch = int(patch) - int(patch) % 2

    for step in range(n_steps):
        src = np.empty((batch, 3, patch, patch), dtype=np.float32)
        tgt = np.empty((batch, 3, patch, patch), dtype=np.float32)
        for b in range(batch):
            iso = float(train_isos[int(rng.integers(0, len(train_isos)))])
            eligible = [e for e in clean_bank if float(e.get("min_iso", 0.0)) <= iso]
            if not eligible:
                eligible = [e for e in clean_bank if float(e.get("min_iso", 0.0)) <= 0.0]
            entry = eligible[int(rng.integers(0, len(eligible)))]
            img = entry["mosaic"]
            h, w = img.shape[:2]
            r = int(rng.integers(0, h - patch + 1))
            c = int(rng.integers(0, w - patch + 1))
            r -= r % 2
            c -= c % 2
            # Keep patch inside frame after even snap.
            if r + patch > h:
                r = h - patch - (h - patch) % 2
            if c + patch > w:
                c = w - patch - (w - patch) % 2
            noisy_rgb, clean_rgb = synthetic_train_pair(
                img, cal, iso=iso, r0=r, c0=c, patch=patch, rng=rng
            )
            # Geometric aug on demosaiced RGB (safe; CFA phase already resolved).
            if rng.random() < 0.5:
                noisy_rgb = np.flip(noisy_rgb, axis=1).copy()
                clean_rgb = np.flip(clean_rgb, axis=1).copy()
            if rng.random() < 0.5:
                noisy_rgb = np.flip(noisy_rgb, axis=0).copy()
                clean_rgb = np.flip(clean_rgb, axis=0).copy()
            k = int(rng.integers(0, 4))
            if k:
                noisy_rgb = np.rot90(noisy_rgb, k, axes=(0, 1)).copy()
                clean_rgb = np.rot90(clean_rgb, k, axes=(0, 1)).copy()
            src[b] = np.moveaxis(noisy_rgb, -1, 0)
            tgt[b] = np.moveaxis(clean_rgb, -1, 0)

        x = torch.from_numpy(src).to(device)
        y = torch.from_numpy(tgt).to(device)
        opt.zero_grad()
        pred = net(x)
        loss = torch.mean((pred - y) ** 2)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % log_every == 0 or step == 0:
            print(f"  train step {step + 1}/{n_steps}: loss={losses[-1]:.6g}")

    return net, losses


def _geom_aug_pair(
    a: np.ndarray, b: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Identical hflip / vflip / rot90 on a demosaiced RGB pair."""
    if rng.random() < 0.5:
        a = np.flip(a, axis=1).copy()
        b = np.flip(b, axis=1).copy()
    if rng.random() < 0.5:
        a = np.flip(a, axis=0).copy()
        b = np.flip(b, axis=0).copy()
    k = int(rng.integers(0, 4))
    if k:
        a = np.rot90(a, k, axes=(0, 1)).copy()
        b = np.rot90(b, k, axes=(0, 1)).copy()
    return a, b


def train_denoiser_n2n(
    burst_bank: list[dict[str, Any]],
    cal,
    *,
    n_steps: int = 2000,
    batch: int = 16,
    patch: int = 64,
    lr: float = 1e-3,
    seed: int = 0,
    device=None,
    log_every: int = 200,
) -> tuple[object, list[float]]:
    """Train Noise2Noise on real burst frame pairs (no clean target).

    Each ``burst_bank`` entry needs ``aligned`` mosaics shaped (N,H,W) in DN and
    optional ``exclude_frames`` (e.g. eval frame 0) so the held-out noisy input
    is never a training source. Loss is MSE(net(frame_i), frame_j) after the
    shared black/shading/WB/MHC path to linear RGB.
    """
    import torch
    from isp.linear_rgb import mosaic_to_linear_rgb

    device = device or torch_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    net = make_denoiser(in_channels=3).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    losses: list[float] = []
    net.train()
    patch = int(patch) - int(patch) % 2

    usable = []
    for entry in burst_bank:
        aligned = np.asarray(entry["aligned"])
        n = int(aligned.shape[0])
        exclude = {int(x) for x in entry.get("exclude_frames", ())}
        idxs = [i for i in range(n) if i not in exclude]
        if len(idxs) < 2:
            raise ValueError(
                f"{entry.get('name', '?')}: need ≥2 frames after exclude={exclude}"
            )
        usable.append({**entry, "aligned": aligned, "frame_idxs": idxs})

    for step in range(n_steps):
        src = np.empty((batch, 3, patch, patch), dtype=np.float32)
        tgt = np.empty((batch, 3, patch, patch), dtype=np.float32)
        for b in range(batch):
            entry = usable[int(rng.integers(0, len(usable)))]
            aligned = entry["aligned"]
            idxs = entry["frame_idxs"]
            i = int(idxs[int(rng.integers(0, len(idxs)))])
            j = int(idxs[int(rng.integers(0, len(idxs)))])
            while j == i:
                j = int(idxs[int(rng.integers(0, len(idxs)))])
            h, w = aligned.shape[1], aligned.shape[2]
            r = int(rng.integers(0, h - patch + 1))
            c = int(rng.integers(0, w - patch + 1))
            r -= r % 2
            c -= c % 2
            if r + patch > h:
                r = h - patch - (h - patch) % 2
            if c + patch > w:
                c = w - patch - (w - patch) % 2
            crop_i = aligned[i, r : r + patch, c : c + patch]
            crop_j = aligned[j, r : r + patch, c : c + patch]
            origin = (r, c)
            rgb_i = mosaic_to_linear_rgb(crop_i, cal, origin=origin).astype(np.float32)
            rgb_j = mosaic_to_linear_rgb(crop_j, cal, origin=origin).astype(np.float32)
            rgb_i, rgb_j = _geom_aug_pair(rgb_i, rgb_j, rng)
            src[b] = np.moveaxis(rgb_i, -1, 0)
            tgt[b] = np.moveaxis(rgb_j, -1, 0)

        x = torch.from_numpy(src).to(device)
        y = torch.from_numpy(tgt).to(device)
        opt.zero_grad()
        pred = net(x)
        loss = torch.mean((pred - y) ** 2)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % log_every == 0 or step == 0:
            print(f"  n2n step {step + 1}/{n_steps}: loss={losses[-1]:.6g}")

    return net, losses


def denoise_image(net, rgb: np.ndarray, device=None, tile: int = 512) -> np.ndarray:
    """Run the network on a full HxWx3 image, tiling if needed."""
    import torch

    device = device or torch_device()
    net.eval()
    rgb = np.asarray(rgb, dtype=np.float32)
    h, w, _ = rgb.shape
    if h <= tile and w <= tile:
        with torch.no_grad():
            t = torch.from_numpy(np.moveaxis(rgb, -1, 0))[None].to(device)
            out = net(t)[0].detach().cpu().numpy()
        return np.clip(np.moveaxis(out, 0, -1), 0.0, 1.0)

    # Overlap-tile for large frames.
    pad = 16
    out = np.zeros_like(rgb)
    weight = np.zeros((h, w), dtype=np.float32)
    for r0 in range(0, h, tile - 2 * pad):
        for c0 in range(0, w, tile - 2 * pad):
            r1 = min(r0 + tile, h)
            c1 = min(c0 + tile, w)
            r0c = max(0, r1 - tile)
            c0c = max(0, c1 - tile)
            patch = rgb[r0c:r1, c0c:c1]
            with torch.no_grad():
                t = torch.from_numpy(np.moveaxis(patch, -1, 0))[None].to(device)
                pred = net(t)[0].detach().cpu().numpy()
            pred = np.moveaxis(pred, 0, -1)
            # Feather the overlap.
            wr = np.ones(pred.shape[:2], dtype=np.float32)
            if r0c > 0:
                wr[:pad, :] *= np.linspace(0, 1, pad)[:, None]
            if c0c > 0:
                wr[:, :pad] *= np.linspace(0, 1, pad)[None, :]
            if r1 < h:
                wr[-pad:, :] *= np.linspace(1, 0, pad)[:, None]
            if c1 < w:
                wr[:, -pad:] *= np.linspace(1, 0, pad)[None, :]
            out[r0c:r1, c0c:c1] += pred * wr[..., None]
            weight[r0c:r1, c0c:c1] += wr
    out /= np.maximum(weight[..., None], 1e-6)
    return np.clip(out, 0.0, 1.0)


def save_checkpoint(net, path: str | Path, meta: dict | None = None) -> None:
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"state_dict": net.state_dict(), "meta": meta or {}}
    torch.save(payload, path)


def load_checkpoint(path: str | Path, device=None):
    import torch

    device = device or torch_device()
    payload = torch.load(path, map_location=device, weights_only=False)
    meta = payload.get("meta", {}) or {}
    net = make_denoiser(
        in_channels=3,
        depth=int(meta.get("depth", DEFAULT_DEPTH)),
        channels=int(meta.get("channels", DEFAULT_CHANNELS)),
    ).to(device)
    net.load_state_dict(payload["state_dict"])
    net.eval()
    return net, meta


def export_onnx(net, path: str | Path, device=None) -> Path:
    import torch

    device = device or torch_device()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    net = net.to(device).eval()
    dummy = torch.zeros(1, 3, 256, 256, device=device)
    torch.onnx.export(
        net,
        dummy,
        str(path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {2: "height", 3: "width"},
            "output": {2: "height", 3: "width"},
        },
        dynamo=True,
    )
    return path
