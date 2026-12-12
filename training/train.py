"""train.py -- file 4 of the acoustic-keystroke reproduction pipeline.

Trains one of the file-3 classifiers on the file-2 dataset (.npz of 64x64
log-mel images) and saves the best-val checkpoint.
"""

import argparse
import hashlib
import os
import re
import sys
from dataclasses import dataclass

import numpy as np

import features as ft
from model import build_model, count_parameters

MAX_LR = 5e-4             # 1e-3 collapses training to random accuracy over 1100 epochs
EPOCHS = 1100
BATCH_SIZE = 16
VAL_FRAC = 0.2
GRAD_CLIP_NORM = 1.0
MIN_LR_FACTOR = 0.0       # linear anneal endpoint (fraction of MAX_LR at last epoch)
EVAL_BATCH_SIZE = 64


# ----------------------------------------------------------------------------
# Device selection
# ----------------------------------------------------------------------------
def device_index(spec):
    """Return the GPU ordinal named by a device spec.

    Args:
        spec: A device spec such as 'cpu', 'cuda', or 'cuda:N'.

    Returns:
        The integer N for 'cuda:N'; None for 'cuda' or 'cpu'.
    """
    spec = str(spec).strip().lower()
    if spec.startswith("cuda:"):
        return int(spec.split(":", 1)[1])
    return None


def _resolve_auto_device(cuda_ready, cuda_built, verbose):
    """Pick cuda when it is usable, otherwise cpu, for an 'auto' device spec.

    Args:
        cuda_ready: True if a CUDA device is visible and usable.
        cuda_built: True if this torch build includes CUDA support.
        verbose: Print the reason when auto resolves to cpu.

    Returns:
        'cuda' or 'cpu'.
    """
    spec = "cuda" if cuda_ready else "cpu"
    if verbose and spec == "cpu":
        why = "torch is the CPU-only build" if not cuda_built else "no CUDA device is visible"
        print(f"device: auto -> cpu ({why})")
    return spec


def _validate_cuda_spec(spec, cuda_built):
    """Check that an explicit cuda or cuda:N spec names a GPU this machine can use.

    Args:
        spec: Normalized spec string, already known not to be 'auto' or 'cpu'.
        cuda_built: True if this torch build includes CUDA support.

    Raises:
        RuntimeError: If the spec is malformed, torch is the CPU-only build,
            no CUDA device is visible, or the ordinal is out of range.
    """
    import torch

    if spec != "cuda" and not re.fullmatch(r"cuda:\d+", spec):
        raise RuntimeError(
            f"unrecognised device {spec!r}; expected 'auto', 'cpu', 'cuda', or 'cuda:N'"
        )
    if not cuda_built:
        raise RuntimeError(
            f"--device {spec} requested but torch {torch.__version__} is the "
            "CPU-only build (no CUDA runtime compiled in). Install a CUDA "
            "wheel, e.g.:\n"
            "  python -m pip install --index-url "
            "https://download.pytorch.org/whl/cu130 torch==2.12.1+cu130"
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"--device {spec} requested but no CUDA device is visible to torch "
            f"(torch {torch.__version__}, CUDA {torch.version.cuda}). Check "
            "`nvidia-smi` and that the driver supports this CUDA version."
        )

    # Checked here so a bad ordinal fails with this message instead of a torch traceback later.
    idx = device_index(spec)
    n_gpu = torch.cuda.device_count()
    if idx is not None and idx >= n_gpu:
        raise RuntimeError(
            f"--device {spec} requested but this machine has {n_gpu} CUDA "
            f"device(s) (valid: cuda:0..cuda:{n_gpu - 1})"
        )


def _print_cuda_device(spec):
    """Print the requested GPU's name, memory, and the torch and CUDA versions.

    Args:
        spec: A validated 'cuda' or 'cuda:N' spec.
    """
    import torch

    idx = device_index(spec)
    shown = idx if idx is not None else torch.cuda.current_device()
    free_b, total_b = torch.cuda.mem_get_info(shown)
    print(f"device: {spec} -> [{shown}] {torch.cuda.get_device_name(shown)} "
          f"({total_b / 1024**3:.1f} GiB total, {free_b / 1024**3:.1f} GiB free), "
          f"torch {torch.__version__} / CUDA {torch.version.cuda}")


def resolve_device(spec="auto", verbose=True):
    """Resolve a device spec to a concrete torch device string, raising instead of falling back.

    Args:
        spec: 'auto', 'cpu', 'cuda', or 'cuda:N'. None means 'auto'; an
            empty string is rejected.
        verbose: Print the resolved device, and for cuda its name and memory.

    Returns:
        The resolved device string: 'cpu', 'cuda', or 'cuda:N'.

    Raises:
        RuntimeError: If spec is malformed or names a CUDA device that is
            not available.
    """
    import torch

    spec = "auto" if spec is None else str(spec).strip().lower()
    cuda_built = torch.version.cuda is not None
    cuda_ready = cuda_built and torch.cuda.is_available()

    if spec == "auto":
        spec = _resolve_auto_device(cuda_ready, cuda_built, verbose)
    if spec == "cpu":
        return spec

    _validate_cuda_spec(spec, cuda_built)
    if verbose:
        _print_cuda_device(spec)
    return spec


# ----------------------------------------------------------------------------
# Dataset content hash, checked by evaluate.py against each checkpoint
# ----------------------------------------------------------------------------
def dataset_hash(X, Y):
    """Compute a SHA-256 digest of X (as float32) and Y (as int64) that changes with content or row order.

    Args:
        X: Array of images.
        Y: Array of integer labels.

    Returns:
        Hex-encoded SHA-256 digest string.
    """
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(Y, dtype=np.int64).tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Per-class stratified split
# ----------------------------------------------------------------------------
def stratified_split(Y, val_frac=VAL_FRAC, seed=0):
    """Split indices into train and val per class, keeping single-sample classes entirely in train.

    Args:
        Y: Array of integer labels.
        val_frac: Target fraction of each class held out for validation.
        seed: Seed for the shuffle.

    Returns:
        Tuple (train_index, val_index), each a sorted int64 array.
    """
    rng = np.random.default_rng(seed)
    Y = np.asarray(Y)
    train_idx, val_idx = [], []
    for cls in np.unique(Y):
        idx = np.flatnonzero(Y == cls)
        rng.shuffle(idx)
        if len(idx) < 2:
            train_idx.extend(idx.tolist())
            continue
        n_val = min(max(int(round(val_frac * len(idx))), 1), len(idx) - 1)
        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())
    return np.sort(np.array(train_idx, dtype=np.int64)), np.sort(np.array(val_idx, dtype=np.int64))


# ----------------------------------------------------------------------------
# On-the-fly augmentation (image space)
# ----------------------------------------------------------------------------
def _time_shift_spec(img, rng, max_frac=ft.TIME_SHIFT_FRAC):
    """Shift a spectrogram image along its time axis by a random amount, zero-filling the vacated edge.

    Args:
        img: (n_mels, n_frames) spectrogram image.
        rng: numpy Generator to draw the shift from.
        max_frac: Maximum shift as a fraction of n_frames.

    Returns:
        A new shifted image; the input is unchanged.
    """
    return ft.time_shift(img, max_frac=max_frac, rng=rng)


def augment_batch(batch, rng):
    """Apply a fresh time shift and SpecAugment to each image in a numpy batch.

    Args:
        batch: (B, H, W) array of spectrogram images.
        rng: numpy Generator supplying all randomness.

    Returns:
        A new (B, H, W) float32 array; the input is unchanged.
    """
    out = np.empty_like(batch, dtype=np.float32)
    for i in range(batch.shape[0]):
        out[i] = ft.spec_augment(_time_shift_spec(batch[i], rng), rng=rng)
    return out


def _time_shift_torch(batch, gen, max_frac):
    """Shift every image in a (B, H, W) tensor along W by its own random amount, zero-filling the gap.

    Args:
        batch: (B, H, W) tensor of spectrogram images.
        gen: torch Generator to draw the shifts from.
        max_frac: Maximum shift as a fraction of W.

    Returns:
        A new (B, H, W) tensor.
    """
    import torch

    B, H, W = batch.shape
    max_shift = int(round(max_frac * W))
    if max_shift == 0:
        return batch.clone()
    shift = torch.randint(-max_shift, max_shift + 1, (B, 1), generator=gen, device=batch.device)
    src = torch.arange(W, device=batch.device).unsqueeze(0) - shift
    valid = (src >= 0) & (src < W)
    out = torch.gather(batch, 2, src.clamp(0, W - 1).unsqueeze(1).expand(B, H, W))
    return out * valid.unsqueeze(1)


def _random_bands(batch_size, length, width, n_masks, gen, device):
    """Mark n_masks random bands of a fixed width along one axis, independently for each image.

    Args:
        batch_size: Number of images.
        length: Axis length in bins.
        width: Band width in bins.
        n_masks: Number of bands per image.
        gen: torch Generator to draw band positions from.
        device: Device for the returned tensor.

    Returns:
        (batch_size, length) bool tensor, True inside any band.
    """
    import torch

    pos = torch.arange(length, device=device).unsqueeze(0)
    mask = torch.zeros((batch_size, length), dtype=torch.bool, device=device)
    for _ in range(n_masks):
        start = torch.randint(0, max(1, length - width + 1), (batch_size, 1),
                              generator=gen, device=device)
        mask |= (pos >= start) & (pos < start + width)
    return mask


def augment_batch_torch(batch, gen, max_frac=ft.TIME_SHIFT_FRAC,
                        n_masks=ft.SPECAUG_MASKS_PER_AXIS, frac=ft.SPECAUG_FRAC):
    """Apply augment_batch's time shift and SpecAugment on-device, drawing from a torch Generator.

    Args:
        batch: (B, H, W) tensor of spectrogram images.
        gen: torch Generator supplying all randomness.
        max_frac: Maximum time shift as a fraction of W.
        n_masks: Number of frequency masks and number of time masks.
        frac: Mask width as a fraction of H (frequency) or W (time).

    Returns:
        A new (B, H, W) tensor; the input is unchanged.
    """
    import torch

    B, H, W = batch.shape
    out = _time_shift_torch(batch, gen, max_frac)
    mean_val = out.mean(dim=(1, 2), keepdim=True)
    freq = _random_bands(B, H, ft.mask_width(frac, H), n_masks, gen, batch.device)
    time = _random_bands(B, W, ft.mask_width(frac, W), n_masks, gen, batch.device)
    mask = freq.unsqueeze(2) | time.unsqueeze(1)
    return torch.where(mask, mean_val.expand_as(out), out)


# ----------------------------------------------------------------------------
# Run setup
# ----------------------------------------------------------------------------
def _configure_cuda_backend(deterministic, tf32):
    """Set cudnn determinism and autotuning, and TF32 only when explicitly requested.

    Args:
        deterministic: Use deterministic cudnn kernels with the autotuner off;
            otherwise turn the autotuner on.
        tf32: True or False to force TF32 on or off, or None to leave
            torch's setting untouched.
    """
    import torch

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True
    if tf32 is not None:
        torch.backends.cudnn.allow_tf32 = bool(tf32)
        torch.backends.cuda.matmul.allow_tf32 = bool(tf32)


def _seed_torch(seed, on_cuda):
    """Seed torch's CPU and, if used, CUDA RNGs so weight init and dropout are reproducible.

    Args:
        seed: Seed value, shared with the numpy RNG.
        on_cuda: Also seed the CUDA RNG state.
    """
    import torch

    torch.manual_seed(seed)
    if on_cuda:
        torch.cuda.manual_seed_all(seed)


def _to_device(X, Y, device):
    """Copy an image array and its label array to a torch device.

    Args:
        X: (N, H, W) float32 array of images.
        Y: (N,) int64 array of labels.
        device: Target torch device.

    Returns:
        Tuple (X_t, Y_t) of tensors on device.
    """
    import torch

    return torch.from_numpy(X).to(device), torch.from_numpy(Y).to(device)


def _batch_fetcher(X, Y, device, rng, gpu_aug, seed):
    """Build a function that turns a batch of row indices into augmented tensors on device.

    Args:
        X: (N, H, W) float32 array of images.
        Y: (N,) int64 array of labels.
        device: Target torch device.
        rng: numpy Generator used for augmentation on the cpu path.
        gpu_aug: Upload the whole pool once and augment on-device with a
            torch Generator seeded from seed.
        seed: Seed for the on-device Generator.

    Returns:
        A function mapping an int64 index array to (xb, yb), where xb is
        (b, 1, H, W) and yb is (b,), both on device.
    """
    import torch

    if not gpu_aug:
        def fetch(bidx):
            """Augment the rows on the host with numpy, then upload them.

            Args:
                bidx: int64 array of row indices.

            Returns:
                Tuple (xb, yb) of tensors on device.
            """
            xb, yb = _to_device(augment_batch(X[bidx], rng), Y[bidx], device)
            return xb.unsqueeze(1), yb

        return fetch

    X_dev, Y_dev = _to_device(X, Y, device)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    def fetch(bidx):
        """Index the device-resident pool and augment the rows there.

        Args:
            bidx: int64 array of row indices.

        Returns:
            Tuple (xb, yb) of tensors on device.
        """
        bt = torch.from_numpy(bidx).to(device)
        return augment_batch_torch(X_dev[bt], gen).unsqueeze(1), Y_dev[bt]

    return fetch


def _build_run_env(device, on_cuda, gpu_aug, seed):
    """Record the device, versions, and backend settings torch reports for this run.

    Args:
        device: The resolved torch device string.
        on_cuda: Whether device is a cuda device.
        gpu_aug: Whether the on-device augmentation path is in use.
        seed: The seed used for this run.

    Returns:
        Provenance dict, stored under the checkpoint's "run_env" key.
    """
    import torch

    def cuda_flag(value):
        """Report a backend flag on cuda runs only.

        Args:
            value: The flag's current value.

        Returns:
            bool(value) on a cuda run, otherwise None.
        """
        return bool(value) if on_cuda else None

    gpu_idx = device_index(device)
    if gpu_idx is None and on_cuda:
        gpu_idx = torch.cuda.current_device()
    return {
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(gpu_idx) if on_cuda else None,
        "aug": "gpu" if gpu_aug else "cpu",
        "tf32_cudnn": cuda_flag(torch.backends.cudnn.allow_tf32),
        "tf32_matmul": cuda_flag(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_benchmark": cuda_flag(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": cuda_flag(torch.backends.cudnn.deterministic),
        "seed": int(seed),
    }


def _checkpoint_meta(kind, labels, train_idx, val_idx, X, Y, run_env):
    """Collect the checkpoint fields that stay fixed for a whole run.

    Args:
        kind: Model architecture name.
        labels: Class names, indexed by label id.
        train_idx: Training row indices.
        val_idx: Validation row indices.
        X: The full training pool's images.
        Y: The full training pool's labels.
        run_env: Provenance dict from _build_run_env.

    Returns:
        Dict with model_kind, labels, val_index, train_index, data_hash,
        n_samples, and run_env.
    """
    return {
        "model_kind": kind,
        "labels": list(labels),
        "val_index": np.array(val_idx, dtype=np.int64),
        "train_index": np.array(train_idx, dtype=np.int64),
        "data_hash": dataset_hash(X, Y),
        "n_samples": int(X.shape[0]),
        "run_env": run_env,
    }


def _print_train_header(model, meta):
    """Print the one-line run summary shown at the start of a verbose run.

    Args:
        model: The model being trained.
        meta: Run metadata from _checkpoint_meta.
    """
    env = meta["run_env"]
    line = (f"model={meta['model_kind']}  params={count_parameters(model):,}  "
            f"samples={meta['n_samples']}  train={len(meta['train_index'])}  "
            f"val={len(meta['val_index'])}  classes={len(meta['labels'])}  "
            f"device={env['device']}  aug={env['aug']}  seed={env['seed']}")
    if env["device"].startswith("cuda"):
        line += (f"  tf32(cudnn/matmul)={_on_off(env['tf32_cudnn'])}/{_on_off(env['tf32_matmul'])}"
                 f"  deterministic={_on_off(env['cudnn_deterministic'])}")
    print(line)


def _on_off(flag):
    """Return "on" or "off" for a boolean flag.

    Args:
        flag: Value to describe.

    Returns:
        "on" if flag is truthy, otherwise "off".
    """
    return "on" if flag else "off"


# ----------------------------------------------------------------------------
# Training loop
# ----------------------------------------------------------------------------
@dataclass
class _Run:
    """The model, optimizer, data, and metadata one training run's epoch loop works on.

    Attributes:
        model: The model being trained.
        opt: Its optimizer.
        fetch: Function from _batch_fetcher.
        rng: numpy Generator for batch order and cpu augmentation.
        train_idx: Training row indices.
        Xv: Validation images on device.
        Yv: Validation labels on device.
        meta: Fixed checkpoint fields from _checkpoint_meta.
    """

    model: object
    opt: object
    fetch: object
    rng: np.random.Generator
    train_idx: np.ndarray
    Xv: object
    Yv: object
    meta: dict


def _annealed_lr(epoch, epochs, lr, min_lr_factor):
    """Return the linearly annealed learning rate for an epoch, decaying from lr toward lr * min_lr_factor.

    Args:
        epoch: Epoch index, starting at 0.
        epochs: Total number of epochs; dividing by it keeps the last epoch's rate above the floor.
        lr: Learning rate at epoch 0.
        min_lr_factor: Fraction of lr the anneal decays toward.

    Returns:
        The learning rate for this epoch.
    """
    factor = 1.0 - (1.0 - min_lr_factor) * (epoch / epochs)
    return lr * max(factor, min_lr_factor)


def _run_train_epoch(run, batch_size):
    """Train for one pass over a fresh shuffle of the training rows.

    Args:
        run: The _Run being trained.
        batch_size: Training batch size.

    Returns:
        The final batch's loss tensor.
    """
    import torch
    import torch.nn.functional as Fnn

    run.model.train()
    perm = run.rng.permutation(run.train_idx)
    for start in range(0, len(perm), batch_size):
        xb, yb = run.fetch(perm[start:start + batch_size])
        run.opt.zero_grad()
        loss = Fnn.cross_entropy(run.model(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(run.model.parameters(), GRAD_CLIP_NORM)
        run.opt.step()
    return loss


def _accuracy(model, Xv, Yv, batch_size=EVAL_BATCH_SIZE):
    """Compute top-1 accuracy in eval mode over images and labels already on the model's device.

    Args:
        model: The model to evaluate.
        Xv: (N, H, W) tensor of images.
        Yv: (N,) tensor of integer labels.
        batch_size: Inference batch size.

    Returns:
        Fraction of Xv classified correctly; 0.0 if Xv is empty.
    """
    import torch

    n = Xv.shape[0]
    if n == 0:
        return 0.0
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=Xv.device)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            pred = model(Xv[start:start + batch_size].unsqueeze(1)).argmax(dim=1)
            correct += (pred == Yv[start:start + batch_size]).sum()
    return int(correct.item()) / n


def _build_checkpoint(model, meta, epoch, val_acc):
    """Snapshot the model's weights on the CPU together with the run metadata.

    Args:
        model: The model to snapshot.
        meta: Fixed checkpoint fields from _checkpoint_meta.
        epoch: Epoch this checkpoint was taken at.
        val_acc: Validation accuracy at this epoch.

    Returns:
        Checkpoint dict with state_dict, epoch, val_acc, and every key in meta.
    """
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return {**meta, "state_dict": state, "epoch": epoch, "val_acc": float(val_acc)}


def _save(ckpt, out_path):
    """Write a checkpoint with torch.save, or do nothing if out_path is falsy.

    Args:
        ckpt: Checkpoint dict.
        out_path: Destination path, or None or "" to skip.
    """
    import torch

    if out_path:
        torch.save(ckpt, out_path)


def _record_epoch(history, epoch, loss, val_acc, cur_lr):
    """Append one epoch's metrics to the training history.

    Args:
        history: Dict of per-epoch lists, updated in place.
        epoch: Epoch index.
        loss: Final training-batch loss tensor for this epoch.
        val_acc: Validation accuracy for this epoch.
        cur_lr: Learning rate used this epoch.
    """
    history["epoch"].append(int(epoch))
    history["loss"].append(float(loss.detach()))
    history["val_acc"].append(float(val_acc))
    history["lr"].append(float(cur_lr))


def _maybe_print_progress(epoch, epochs, history, best_acc, verbose):
    """Print the latest epoch's metrics about 20 times over a run, and on the last epoch.

    Args:
        epoch: Epoch index.
        epochs: Total number of epochs.
        history: Training history, whose last entry is this epoch.
        best_acc: Best validation accuracy so far.
        verbose: Print nothing when False.
    """
    if verbose and (epoch % max(1, epochs // 20) == 0 or epoch == epochs - 1):
        print(f"  epoch {epoch:4d}/{epochs}  loss={history['loss'][-1]:.4f}  "
              f"val_acc={history['val_acc'][-1]:.3f}  best={best_acc:.3f}  "
              f"lr={history['lr'][-1]:.2e}")


def _train_loop(run, lr_schedule, batch_size, out_path, verbose):
    """Train for one epoch per learning rate in lr_schedule, saving a checkpoint whenever val accuracy ties or beats the best.

    Args:
        run: The _Run to train.
        lr_schedule: Learning rate for each epoch.
        batch_size: Training batch size.
        out_path: Checkpoint path, or falsy to skip saving.
        verbose: Print periodic progress lines.

    Returns:
        Tuple (best_acc, best_ckpt, history). history holds per-epoch lists
        of epoch, loss, val_acc, and lr.
    """
    epochs = len(lr_schedule)
    best_acc, best_ckpt = -1.0, None
    history = {"epoch": [], "loss": [], "val_acc": [], "lr": []}
    for epoch, cur_lr in enumerate(lr_schedule):
        for group in run.opt.param_groups:
            group["lr"] = cur_lr
        loss = _run_train_epoch(run, batch_size)
        val_acc = _accuracy(run.model, run.Xv, run.Yv)
        _record_epoch(history, epoch, loss, val_acc, cur_lr)

        if val_acc >= best_acc:
            best_acc = val_acc
            best_ckpt = _build_checkpoint(run.model, run.meta, epoch, val_acc)
            _save(best_ckpt, out_path)
        _maybe_print_progress(epoch, epochs, history, best_acc, verbose)
    return best_acc, best_ckpt, history


def _print_train_summary(history, best_acc, out_path):
    """Print the best accuracy and the last 100 epochs' mean and max val accuracy.

    Args:
        history: Training history from _train_loop.
        best_acc: Best validation accuracy.
        out_path: Where the checkpoint was saved.
    """
    tail = history["val_acc"][-100:]
    print(f"best val_acc={best_acc:.3f}  saved -> {out_path}")
    if tail:
        print(f"  (last 100 epochs: mean {float(np.mean(tail)):.3f}, "
              f"max {float(np.max(tail)):.3f} -- the gap to `best` is selection optimism)")


def _prepare_run(X, Y, labels, kind, lr, val_frac, seed, device, gpu_aug):
    """Split the data, seed the RNGs, and build the model, optimizer, and data feeds for a run.

    Args:
        X: (N, H, W) float32 array of images.
        Y: (N,) int64 array of labels.
        labels: Class names, indexed by label id.
        kind: Model architecture, passed to build_model.
        lr: Initial learning rate.
        val_frac: Fraction of each class held out for validation.
        seed: Seeds the split, numpy augmentation, and torch.
        device: A resolved torch device string.
        gpu_aug: Use the on-device augmentation path.

    Returns:
        A _Run ready for _train_loop.
    """
    import torch

    on_cuda = str(device).startswith("cuda")
    train_idx, val_idx = stratified_split(Y, val_frac, seed)
    rng = np.random.default_rng(seed)
    _seed_torch(seed, on_cuda)

    model = build_model(kind, num_classes=len(labels)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xv, Yv = _to_device(X[val_idx], Y[val_idx], device)
    fetch = _batch_fetcher(X, Y, device, rng, gpu_aug, seed)

    run_env = _build_run_env(device, on_cuda, gpu_aug, seed)
    meta = _checkpoint_meta(kind, labels, train_idx, val_idx, X, Y, run_env)
    return _Run(model, opt, fetch, rng, train_idx, Xv, Yv, meta)


def train_model(X, Y, labels, kind="cnn", epochs=EPOCHS, batch_size=BATCH_SIZE,
                lr=MAX_LR, val_frac=VAL_FRAC, seed=0, device="cpu",
                out_path="checkpoint.pt", min_lr_factor=MIN_LR_FACTOR, verbose=True,
                aug="cpu", tf32=None, deterministic=False):
    """Train a classifier on (X, Y) and save the best-val checkpoint, with the full history, to out_path.

    The same seed and device reproduce a run bit for bit on CPU, and on CUDA
    when deterministic is True.

    Args:
        X: (N, H, W) array of spectrogram images.
        Y: (N,) array of integer labels.
        labels: Class names, indexed by label id.
        kind: Model architecture, passed to build_model.
        epochs: Number of training epochs.
        batch_size: Training batch size.
        lr: Initial (maximum) learning rate.
        val_frac: Fraction of each class held out for validation.
        seed: Seeds the numpy and torch RNGs.
        device: An already-resolved torch device string.
        out_path: Checkpoint save path; falsy skips saving.
        min_lr_factor: Fraction of lr the linear anneal decays toward.
        verbose: Print progress and a final summary.
        aug: "cpu" for numpy augmentation, or "gpu" for on-device
            augmentation with its own RNG stream; "gpu" falls back to "cpu"
            on a cpu device.
        tf32: True or False to force TF32 on or off on cuda, or None to
            leave torch's setting untouched.
        deterministic: Make a cuda run bit-reproducible, at a speed cost.

    Returns:
        Tuple (best_val_acc, checkpoint_dict).
    """
    X = np.ascontiguousarray(X, dtype=np.float32)
    Y = np.ascontiguousarray(Y, dtype=np.int64)

    on_cuda = str(device).startswith("cuda")
    gpu_aug = aug == "gpu" and on_cuda
    if aug == "gpu" and not on_cuda and verbose:
        print("warning: --aug gpu ignored on a cpu device; using the numpy path")
    if on_cuda:
        _configure_cuda_backend(deterministic, tf32)

    run = _prepare_run(X, Y, labels, kind, lr, val_frac, seed, device, gpu_aug)
    if verbose:
        _print_train_header(run.model, run.meta)

    lr_schedule = [_annealed_lr(e, epochs, lr, min_lr_factor) for e in range(epochs)]
    best_acc, best_ckpt, history = _train_loop(run, lr_schedule, batch_size, out_path, verbose)

    if best_ckpt is not None:
        best_ckpt["history"] = history
        _save(best_ckpt, out_path)
    if verbose:
        _print_train_summary(history, best_acc, out_path)
    return best_acc, best_ckpt


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def build_parser():
    """Build the argument parser for the training CLI.

    Returns:
        Configured argparse.ArgumentParser.
    """
    p = argparse.ArgumentParser(description="Train the acoustic-keystroke classifier.")
    p.add_argument("--data", default="dataset.npz", help="input dataset .npz (the pool; default: dataset.npz)")
    p.add_argument("--model", default="cnn", choices=["cnn", "coatnet"], help="model kind")
    p.add_argument("--out", default="checkpoint.pt", help="output checkpoint path")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--lr", type=float, default=MAX_LR)
    p.add_argument("--val-frac", type=float, default=VAL_FRAC)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto",
                   help="auto (default: cuda if usable, else cpu), cpu, cuda, or cuda:N. "
                        "An explicit cuda that cannot be honoured is an error, not a fallback.")
    p.add_argument("--aug", default="cpu", choices=["cpu", "gpu"],
                   help="augmentation path: cpu = numpy, comparable to a CPU run at the "
                        "same seed (default); gpu = on-device, faster, different RNG stream")
    # Tri-state, so the default leaves torch's own TF32 setting untouched.
    p.add_argument("--tf32", dest="tf32", action="store_const", const=True, default=None,
                   help="force TF32 on for cuda runs (faster, fewer mantissa bits)")
    p.add_argument("--no-tf32", dest="tf32", action="store_const", const=False,
                   help="force TF32 off for cuda runs (closer to CPU float behaviour)")
    p.add_argument("--deterministic", action="store_true",
                   help="make cuda runs bit-reproducible run-to-run (cudnn.deterministic "
                        "on, autotuner off), at some speed cost. Use it for any number "
                        "you intend to publish.")
    return p


def main(argv=None):
    """Load a dataset, resolve the device, and train a model from command-line arguments.

    Args:
        argv: Argument list to parse; defaults to sys.argv when None.

    Returns:
        Process exit code: 0 on success, 2 if the dataset is missing or the
        device cannot be used.
    """
    args = build_parser().parse_args(argv)
    if not os.path.isfile(args.data):
        print(f"error: dataset not found: {args.data}", file=sys.stderr)
        return 2

    try:
        device = resolve_device(args.device)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    X, Y, labels = ft.load_dataset(args.data)
    print(f"loaded pool: {X.shape[0]} clips, {len(labels)} classes from {args.data}")
    train_model(X, Y, labels, kind=args.model, epochs=args.epochs,
                batch_size=args.batch_size, lr=args.lr, val_frac=args.val_frac,
                seed=args.seed, device=device, out_path=args.out,
                aug=args.aug, tf32=args.tf32, deterministic=args.deterministic)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
