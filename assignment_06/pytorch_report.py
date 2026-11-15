"""Assignment 6: tensors, autograd, and layers on an image.

Items run in order. An item that is not written yet raises NotImplementedError,
which stops the run there; everything computed before it is still written to
assignment_06_results.tex, so the report can \\input it as the items fill in.

Run from anywhere:  .venv\\Scripts\\python.exe project_2\\assignment_06\\pytorch_report.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG_DIR = HERE / "figures"
FIG_DPI = 300
RESULTS_TEX = HERE / "assignment_06_results.tex"

# Any RGB image already on disk; HWC layout after load.
IMAGE_PATH = ROOT / "project_2" / "assignment_05" / "figures" / "a05_reference.png"


# Part 1: tensors and layout

def item01_torch_device(results):
    """Import torch, print version, and pick CUDA / MPS / CPU."""
    import torch

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"torch {torch.__version__}")
    print(f"device {device}")
    if device.type == "cuda":
        print(f"GPU {torch.cuda.get_device_name(0)}")
    elif device.type == "mps":
        print("MPS has no float64; keep tensors float32")

    results["TorchVersion"] = torch.__version__
    results["TorchDevice"] = str(device)
    results["_device"] = device


def item02_image_to_nchw(results):
    """Load IMAGE_PATH as HWC NumPy, convert to float32 NCHW tensor; print both shapes."""
    import torch

    image = plt.imread(IMAGE_PATH)
    if image.ndim == 2:
        image = image[..., np.newaxis]
    if image.shape[-1] == 4:
        image = image[..., :3]
    image = np.asarray(image, dtype=np.float32)

    # HWC -> NCHW with a singleton batch dim.
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
    device = results.get("_device", torch.device("cpu"))
    tensor = tensor.to(device)

    print(f"numpy HWC {tuple(image.shape)}")
    print(f"tensor NCHW {tuple(tensor.shape)} on {tensor.device}")

    results["ImageHwcShape"] = str(tuple(image.shape))
    results["TensorNchwShape"] = str(tuple(tensor.shape))
    results["_image_hwc"] = image
    results["_tensor_nchw"] = tensor


def item03_round_trip(results):
    """Convert the tensor back to HWC NumPy and assert equality with the original."""
    image = results["_image_hwc"]
    tensor = results["_tensor_nchw"]

    # NCHW -> HWC: drop batch, then C,H,W -> H,W,C.
    back = tensor.detach().cpu().squeeze(0).permute(1, 2, 0).numpy()
    assert back.shape == image.shape, f"shape {back.shape} != {image.shape}"
    assert np.array_equal(back, image), (
        f"round-trip max |diff| {np.max(np.abs(back.astype(np.float64) - image.astype(np.float64))):.3g}"
    )

    print(f"round-trip HWC {tuple(back.shape)} equals original (max |diff| 0)")
    results["RoundTripOk"] = "true"


# Part 2: autograd and a training loop

def item04_autograd_check(results):
    """Compare autograd derivative of a scalar f(x) against a hand-worked expression.

    f(x) = x^3 * sin(x)
    f'(x) = 3 x^2 sin(x) + x^3 cos(x)   (product rule)
    """
    import torch

    device = results.get("_device", torch.device("cpu"))
    # MPS has no float64; float32 is fine for this check.
    dtype = torch.float64
    x0 = 1.2
    x = torch.tensor(x0, dtype=dtype, device=device, requires_grad=True)
    f = (x ** 3) * torch.sin(x)
    f.backward()
    autograd_df = float(x.grad)

    # Hand derivative at the same point (NumPy / Python floats).
    hand_df = 3.0 * (x0 ** 2) * np.sin(x0) + (x0 ** 3) * np.cos(x0)
    diff = abs(autograd_df - hand_df)

    print(f"f(x) = x^3 sin(x) at x = {x0}")
    print(f"autograd f'(x) = {autograd_df:.12g}")
    print(f"hand     f'(x) = {hand_df:.12g}")
    print(f"|diff|         = {diff:.3g}")

    results["AutogradX"] = f"{x0:g}"
    results["AutogradDf"] = f"{autograd_df:.12g}"
    results["HandDf"] = f"{hand_df:.12g}"
    results["AutogradDiff"] = f"{diff:.3g}"


def item05_line_fit(results):
    """Fit slope and intercept by hand-written GD; compare to np.linalg.lstsq."""
    import torch

    device = results.get("_device", torch.device("cpu"))
    dtype = torch.float32 if device.type == "mps" else torch.float64
    rng = np.random.default_rng(0)

    true_m, true_b = 2.5, -1.0
    x_np = np.linspace(-1.0, 1.0, 20)
    y_np = true_m * x_np + true_b + 0.15 * rng.standard_normal(20)

    # Closed-form least squares: y ≈ m x + b.
    A = np.column_stack([x_np, np.ones_like(x_np)])
    lstsq_mb, *_ = np.linalg.lstsq(A, y_np, rcond=None)
    lstsq_m, lstsq_b = float(lstsq_mb[0]), float(lstsq_mb[1])

    x = torch.tensor(x_np, dtype=dtype, device=device)
    y = torch.tensor(y_np, dtype=dtype, device=device)
    m = torch.nn.Parameter(torch.zeros((), dtype=dtype, device=device))
    b = torch.nn.Parameter(torch.zeros((), dtype=dtype, device=device))
    opt = torch.optim.SGD([m, b], lr=0.1)
    n_iters = 1000
    losses = []
    for _ in range(n_iters):
        opt.zero_grad()
        loss = torch.mean((m * x + b - y) ** 2)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))

    gd_m, gd_b = float(m.detach()), float(b.detach())
    coef_diff = float(np.hypot(gd_m - lstsq_m, gd_b - lstsq_b))

    print(f"true   m,b = {true_m:g}, {true_b:g}")
    print(f"GD     m,b = {gd_m:.8g}, {gd_b:.8g}")
    print(f"lstsq  m,b = {lstsq_m:.8g}, {lstsq_b:.8g}")
    print(f"|GD - lstsq| = {coef_diff:.3g}")

    results["LineFitGdM"] = f"{gd_m:.8g}"
    results["LineFitGdB"] = f"{gd_b:.8g}"
    results["LineFitLstsqM"] = f"{lstsq_m:.8g}"
    results["LineFitLstsqB"] = f"{lstsq_b:.8g}"
    results["LineFitCoefDiff"] = f"{coef_diff:.3g}"
    results["_line_x"] = x_np
    results["_line_y"] = y_np
    results["_line_fit_losses"] = losses
    results["_line_fit_lr"] = 0.1
    results["_line_fit_iters"] = n_iters


def item06_loss_curve(results):
    """Plot loss against iteration for the fit in item 5."""
    losses = results["_line_fit_losses"]
    lr = results["_line_fit_lr"]
    path = FIG_DIR / "a06_line_fit_loss.png"

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(np.arange(1, len(losses) + 1), losses, color="C0", lw=1.5)
    ax.set_xlabel("iteration")
    ax.set_ylabel("MSE loss")
    ax.set_title(f"Line-fit loss (SGD, lr={lr:g})")
    ax.set_yscale("log")
    ax.grid(True, which="both", ls=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)

    print(f"wrote {path.name} ({len(losses)} iters, final loss {losses[-1]:.6g})")
    results["LineFitLossFig"] = path.name


def item07_learning_rate_fail(results):
    """Raise the learning rate until the fit stops converging; record where it broke."""
    import torch

    device = results.get("_device", torch.device("cpu"))
    dtype = torch.float32 if device.type == "mps" else torch.float64
    x_np = results["_line_x"]
    y_np = results["_line_y"]
    x = torch.tensor(x_np, dtype=dtype, device=device)
    y = torch.tensor(y_np, dtype=dtype, device=device)
    n_iters = results["_line_fit_iters"]
    good_final = results["_line_fit_losses"][-1]

    def run(lr):
        m = torch.nn.Parameter(torch.zeros((), dtype=dtype, device=device))
        b = torch.nn.Parameter(torch.zeros((), dtype=dtype, device=device))
        opt = torch.optim.SGD([m, b], lr=lr)
        losses = []
        for _ in range(n_iters):
            opt.zero_grad()
            loss = torch.mean((m * x + b - y) ** 2)
            loss.backward()
            opt.step()
            val = float(loss.detach())
            losses.append(val)
            if not np.isfinite(val):
                break
        return losses

    def failed(losses):
        arr = np.asarray(losses, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            return True
        # Loss growing without bound (classic step-size blow-up).
        return bool(arr[-1] > arr[0] or np.nanmax(arr) > 100.0 * max(arr[0], good_final))

    # Climb from the working rate until the loss diverges.
    candidates = [0.2, 0.5, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0, 5.0, 10.0]
    broke_lr = None
    broke_losses = None
    last_ok = results["_line_fit_lr"]
    for lr in candidates:
        losses = run(lr)
        ok = not failed(losses)
        print(f"lr={lr:g}: final={losses[-1]!r} {'ok' if ok else 'FAIL'}")
        if ok:
            last_ok = lr
        else:
            broke_lr = lr
            broke_losses = losses
            break

    if broke_lr is None:
        raise RuntimeError("no failing learning rate found in candidate list")

    path = FIG_DIR / "a06_line_fit_loss_fail.png"
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(np.arange(1, len(broke_losses) + 1), broke_losses, color="C3", lw=1.5)
    ax.set_xlabel("iteration")
    ax.set_ylabel("MSE loss")
    ax.set_title(f"Diverging line-fit loss (SGD, lr={broke_lr:g})")
    ax.set_yscale("log")
    ax.grid(True, which="both", ls=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)

    print(f"broke at lr={broke_lr:g} (still ok at {last_ok:g}); wrote {path.name}")
    results["LineFitFailLr"] = f"{broke_lr:g}"
    results["LineFitLastOkLr"] = f"{last_ok:g}"
    results["LineFitFailFig"] = path.name
    results["_line_fit_fail_losses"] = broke_losses


# Part 3: layers on an image
#
# nn.Conv2d notes for item 8: set groups equal to the channel count so channels
# stay separate (matching scipy), and remember both Conv2d and
# scipy.ndimage.correlate do cross-correlation (no kernel flip).

def item08_conv2d_vs_scipy(results):
    """5x5 Gaussian via nn.Conv2d vs scipy.ndimage.correlate / cv2.filter2D; max |diff|."""
    import torch
    import torch.nn as nn
    from scipy.ndimage import correlate

    device = results.get("_device", torch.device("cpu"))
    image = results["_image_hwc"]  # HWC float32
    tensor = results["_tensor_nchw"]  # NCHW on device
    h, w, c = image.shape
    k = 5
    pad = k // 2  # zero-pad so spatial size is unchanged
    sigma = 1.0

    # Normalized 5x5 Gaussian, same kernel for every channel.
    ax = np.arange(k, dtype=np.float64) - (k - 1) / 2.0
    xx, yy = np.meshgrid(ax, ax, indexing="xy")
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    kernel = (kernel / kernel.sum()).astype(np.float32)

    conv = nn.Conv2d(c, c, kernel_size=k, padding=pad, bias=False, groups=c)
    with torch.no_grad():
        # groups=c => weight shape (C, 1, k, k); copy the same kernel into each group.
        weight = torch.from_numpy(kernel).view(1, 1, k, k).repeat(c, 1, 1, 1)
        conv.weight.copy_(weight)
    conv = conv.to(device=device, dtype=tensor.dtype)

    with torch.no_grad():
        torch_out = conv(tensor).detach().cpu().squeeze(0).permute(1, 2, 0).numpy()

    # Per-channel correlate with constant 0 borders matches Conv2d's zero padding.
    scipy_out = np.empty_like(image)
    for ch in range(c):
        scipy_out[..., ch] = correlate(
            image[..., ch], kernel, mode="constant", cval=0.0
        )

    diff = np.abs(torch_out.astype(np.float64) - scipy_out.astype(np.float64))
    max_diff = float(diff.max())
    eps32 = float(np.finfo(np.float32).eps)

    print(f"kernel sum {kernel.sum():.8g}, sigma={sigma:g}, pad={pad}")
    print(f"max |Conv2d - correlate| = {max_diff:.6g}")
    print(f"np.finfo(float32).eps    = {eps32:.6g}")

    results["ConvMaxDiff"] = f"{max_diff:.6g}"
    results["Float32Eps"] = f"{eps32:.6g}"
    results["_conv_kernel"] = kernel
    results["_conv_torch"] = torch_out
    results["_conv_scipy"] = scipy_out
    results["_conv_diff"] = diff
    results["_conv_pad"] = pad


def item09_conv_disagreement(results):
    """If the item-8 difference exceeds float32 rounding, separate border vs interior."""
    diff = results["_conv_diff"]
    pad = results["_conv_pad"]
    eps32 = float(np.finfo(np.float32).eps)
    max_all = float(diff.max())

    # Border = pixels that touch the padded region for a kxk kernel (width = pad).
    border = np.zeros(diff.shape[:2], dtype=bool)
    border[:pad, :] = True
    border[-pad:, :] = True
    border[:, :pad] = True
    border[:, -pad:] = True
    interior = ~border

    max_border = float(diff[border].max()) if border.any() else 0.0
    max_interior = float(diff[interior].max()) if interior.any() else 0.0

    print(f"max |diff| all      = {max_all:.6g}")
    print(f"max |diff| border   = {max_border:.6g}  (pad={pad})")
    print(f"max |diff| interior = {max_interior:.6g}")
    print(f"float32 eps         = {eps32:.6g}")

    # One eps is a lower bound; a 5x5 sum can accumulate a few ulps. The
    # useful check is whether the excess lives on the border (padding bug)
    # or is comparable everywhere (ordinary float32 roundoff).
    if max_border > 10.0 * max(max_interior, eps32):
        cause = (
            "Disagreement is concentrated on the border, so the padding / "
            "border convention still does not match."
        )
    elif max_all > eps32 and max_interior <= 10.0 * eps32:
        cause = (
            f"max |diff| {max_all:.3g} is a few float32 ulps above eps "
            f"{eps32:.3g}, but border ({max_border:.3g}) and interior "
            f"({max_interior:.3g}) match, so it is roundoff in the 5x5 sum, "
            "not a padding mismatch."
        )
    else:
        cause = (
            f"Disagreement is present in the interior (max {max_interior:.3g}), "
            "not just a border-handling mismatch."
        )
    print(cause)

    results["ConvMaxDiffBorder"] = f"{max_border:.6g}"
    results["ConvMaxDiffInterior"] = f"{max_interior:.6g}"
    results["ConvDisagreement"] = cause


def item10_small_network(results):
    """Define a 3–4 layer nn.Module; print total params and check one layer by hand."""
    import torch
    import torch.nn as nn

    class TinyDenoiseNet(nn.Module):
        """Four 3x3 conv layers: 3→16→16→16→3, ReLU between (not after last)."""

        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
            self.conv2 = nn.Conv2d(16, 16, 3, padding=1)
            self.conv3 = nn.Conv2d(16, 16, 3, padding=1)
            self.conv4 = nn.Conv2d(16, 3, 3, padding=1)
            self.act = nn.ReLU(inplace=True)

        def forward(self, x):
            x = self.act(self.conv1(x))
            x = self.act(self.conv2(x))
            x = self.act(self.conv3(x))
            return self.conv4(x)

    device = results.get("_device", torch.device("cpu"))
    net = TinyDenoiseNet().to(device)

    total = sum(p.numel() for p in net.parameters())
    # Hand count for conv2: out*in*kH*kW weights + out biases.
    hand_conv2 = 16 * 16 * 3 * 3 + 16
    torch_conv2 = sum(p.numel() for p in net.conv2.parameters())

    print(f"TinyDenoiseNet total params = {total}")
    print(f"conv2 hand count  = {hand_conv2}  (16*16*3*3 + 16)")
    print(f"conv2 torch count = {torch_conv2}")
    assert hand_conv2 == torch_conv2

    results["NetTotalParams"] = str(total)
    results["NetLayerName"] = "conv2"
    results["NetLayerHand"] = str(hand_conv2)
    results["NetLayerTorch"] = str(torch_conv2)
    results["_denoise_net"] = net


def item11_denoise_train(results):
    """Add Gaussian noise to the image; train the network to recover it; plot loss."""
    import torch

    device = results.get("_device", torch.device("cpu"))
    net = results["_denoise_net"]
    clean = results["_tensor_nchw"].to(device=device, dtype=torch.float32)
    # Match float32 training path on every device (incl. MPS).
    net = net.float()

    sigma = 0.1
    gen = torch.Generator(device=device)
    gen.manual_seed(0)
    noise = torch.randn(clean.shape, generator=gen, device=device, dtype=clean.dtype)
    noisy = clean + sigma * noise

    n_iters = 400
    lr = 1e-3
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    losses = []
    net.train()
    for _ in range(n_iters):
        opt.zero_grad()
        pred = net(noisy)
        loss = torch.mean((pred - clean) ** 2)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))

    net.eval()
    with torch.no_grad():
        restored = net(noisy).detach()

    path = FIG_DIR / "a06_denoise_loss.png"
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(np.arange(1, len(losses) + 1), losses, color="C0", lw=1.5)
    ax.set_xlabel("iteration")
    ax.set_ylabel("MSE loss")
    ax.set_title(f"Denoise train loss (Adam, lr={lr:g}, σ={sigma:g})")
    ax.set_yscale("log")
    ax.grid(True, which="both", ls=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)

    print(f"trained {n_iters} steps; final loss {losses[-1]:.6g}")
    print(f"wrote {path.name}")

    results["DenoiseSigma"] = f"{sigma:g}"
    results["DenoiseIters"] = str(n_iters)
    results["DenoiseFinalLoss"] = f"{losses[-1]:.6g}"
    results["DenoiseLossFig"] = path.name
    results["_denoise_noisy"] = noisy
    results["_denoise_restored"] = restored
    results["_denoise_clean"] = clean
    results["_denoise_losses"] = losses


def item12_psnr(results):
    """PSNR of the noisy image and of the network output, both vs the clean original."""
    clean = results["_denoise_clean"].detach().cpu().numpy()
    noisy = results["_denoise_noisy"].detach().cpu().numpy()
    restored = results["_denoise_restored"].detach().cpu().numpy()
    peak = 1.0  # linear imagery in [0, 1]

    def _psnr(a, b):
        err = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
        if err == 0:
            return float("inf")
        return float(10.0 * np.log10((peak * peak) / err))

    psnr_noisy = _psnr(noisy, clean)
    psnr_restored = _psnr(restored, clean)

    print(f"PSNR peak = {peak:g}")
    print(f"PSNR noisy    vs clean = {psnr_noisy:.2f} dB")
    print(f"PSNR restored vs clean = {psnr_restored:.2f} dB")

    results["PsnrPeak"] = f"{peak:g}"
    results["PsnrNoisy"] = f"{psnr_noisy:.2f}"
    results["PsnrRestored"] = f"{psnr_restored:.2f}"


def _latex_escape(text):
    """Escape characters that are special in LaTeX text mode."""
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in str(text))


def write_results(results):
    """Write every value in `results` as a \\newcommand so the report can \\input it."""
    lines = [
        "% Auto-generated by pytorch_report.py — do not edit by hand.",
        f"% Wrote {sum(1 for k in results if not k.startswith('_'))} public keys.",
    ]
    for key, val in results.items():
        if key.startswith("_"):
            continue
        if not key.isidentifier() or not key[0].isalpha():
            raise ValueError(f"results key {key!r} is not a valid LaTeX command name")
        lines.append(f"\\newcommand{{\\{key}}}{{{_latex_escape(val)}}}")
    RESULTS_TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {RESULTS_TEX.name}")


ITEMS = [
    item01_torch_device,
    item02_image_to_nchw,
    item03_round_trip,
    item04_autograd_check,
    item05_line_fit,
    item06_loss_curve,
    item07_learning_rate_fail,
    item08_conv2d_vs_scipy,
    item09_conv_disagreement,
    item10_small_network,
    item11_denoise_train,
    item12_psnr,
]


def main():
    FIG_DIR.mkdir(exist_ok=True)
    results = {}
    try:
        for item in ITEMS:
            print(f"--- {item.__name__}")
            item(results)
    except NotImplementedError:
        print(f"stopped at {item.__name__}: not written yet")
    finally:
        try:
            write_results(results)
        except NotImplementedError:
            pass


if __name__ == "__main__":
    main()
