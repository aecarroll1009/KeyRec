"""features.py -- File 2 of the acoustic-keystroke reproduction pipeline.

Reads clips/<label>_NN.wav files and turns each clip into a 64x64 log-mel spectrogram
image. Saves the images, integer labels, and label names to a single .npz. Works with
or without librosa, using a pure-numpy fallback that matches librosa's own output.
"""

import argparse
import glob
import os
import sys

import numpy as np

# --- repo layout bootstrap --------------------------------------------------
# Pipeline modules live in training/ and the tools in tools/, so a module in one
# cannot import one from the other by name alone. Put both directories on
# sys.path so every script keeps working when run directly from any cwd.
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_os.path.join(_ROOT, "training"), _os.path.join(_ROOT, "tools")):
    if _d not in _sys.path:
        _sys.path.insert(0, _d)
# ----------------------------------------------------------------------------


# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 500          # the paper uses 225; the ThinkPad's keystrokes ring longer
IMG_SIZE = 64             # output image is N_MELS x IMG_SIZE (time frames)
TOP_DB = 80.0             # power_to_db floor below the max
FMIN = 0.0

TIME_SHIFT_FRAC = 0.4     # +/- 40% of clip length
SPECAUG_MASKS_PER_AXIS = 2
SPECAUG_FRAC = 0.10       # ~10% of the axis length per mask


# ----------------------------------------------------------------------------
# Backend selection, decided once at import time
# ----------------------------------------------------------------------------
try:
    import librosa
    _BACKEND = "librosa"
except ImportError:
    librosa = None
    _BACKEND = "numpy"


def backend_name():
    """Return which mel-spectrogram backend is active.

    Returns:
        "librosa" if librosa is installed, otherwise "numpy".
    """
    return _BACKEND


# ----------------------------------------------------------------------------
# Pure-numpy mel path (must match librosa numerically)
# ----------------------------------------------------------------------------
# Slaney mel scale: linear below 1 kHz, logarithmic above, as librosa uses with htk=False.
_F_SP = 200.0 / 3.0
_MIN_LOG_HZ = 1000.0
_MIN_LOG_MEL = _MIN_LOG_HZ / _F_SP
_LOGSTEP = np.log(6.4) / 27.0


def _hz_to_mel(hz):
    """Convert frequency in Hz to the Slaney mel scale.

    Args:
        hz: Frequency or array of frequencies in Hz.

    Returns:
        float64 array of mel values, same shape as hz.
    """
    hz = np.asarray(hz, dtype=np.float64)
    log_mel = _MIN_LOG_MEL + np.log(np.maximum(hz, 1e-12) / _MIN_LOG_HZ) / _LOGSTEP
    return np.where(hz >= _MIN_LOG_HZ, log_mel, hz / _F_SP)


def _mel_to_hz(mel):
    """Convert Slaney mel values back to frequency in Hz.

    Args:
        mel: Mel value or array of mel values.

    Returns:
        float64 array of frequencies in Hz, same shape as mel.
    """
    mel = np.asarray(mel, dtype=np.float64)
    log_hz = _MIN_LOG_HZ * np.exp(_LOGSTEP * (mel - _MIN_LOG_MEL))
    return np.where(mel >= _MIN_LOG_MEL, log_hz, mel * _F_SP)


def mel_filterbank(sr, n_fft, n_mels, fmin=0.0, fmax=None):
    """Build a triangular mel filterbank with Slaney area normalization, matching librosa.

    Args:
        sr: Sample rate in Hz.
        n_fft: FFT size used to derive the frequency bins.
        n_mels: Number of mel bands.
        fmin: Lowest frequency in Hz.
        fmax: Highest frequency in Hz; defaults to sr / 2.

    Returns:
        float32 array of shape (n_mels, n_fft // 2 + 1).
    """
    if fmax is None:
        fmax = sr / 2.0

    n_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_bins)
    hz_pts = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))

    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(n_mels):
        lo, center, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        rising = (fft_freqs - lo) / max(center - lo, 1e-12)
        falling = (hi - fft_freqs) / max(hi - center, 1e-12)
        fb[m] = np.maximum(0.0, np.minimum(rising, falling)) * (2.0 / max(hi - lo, 1e-12))
    return fb.astype(np.float32)


def _frame_signal_centered(x, n_fft, hop_length):
    """Reflect-pad a signal by n_fft // 2 on each side and split it into overlapping frames.

    Args:
        x: 1-D waveform.
        n_fft: Frame length in samples.
        hop_length: Hop size in samples between frame starts.

    Returns:
        Array of shape (n_frames, n_fft); empty along axis 0 if the padded
        signal is shorter than one frame.
    """
    pad = n_fft // 2
    xp = np.pad(x, (pad, pad), mode="reflect")
    n_frames = 1 + (len(xp) - n_fft) // hop_length
    if n_frames <= 0:
        return np.zeros((0, n_fft), dtype=xp.dtype)
    idx = np.arange(n_fft)[None, :] + hop_length * np.arange(n_frames)[:, None]
    return xp[idx]


def _periodic_hann(n_fft):
    """Build a periodic Hann window (denominator n_fft), matching scipy and librosa.

    Args:
        n_fft: Window length in samples.

    Returns:
        float64 array of shape (n_fft,).
    """
    n = np.arange(n_fft)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / n_fft)


def melspectrogram_numpy(x, sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS):
    """Compute a power mel-spectrogram without librosa.

    Args:
        x: 1-D waveform.
        sr: Sample rate in Hz.
        n_fft: FFT size.
        hop_length: Hop size in samples between frames.
        n_mels: Number of mel bands.

    Returns:
        float32 array of shape (n_mels, n_frames).
    """
    frames = _frame_signal_centered(x.astype(np.float64), n_fft, hop_length)
    if frames.shape[0] == 0:
        return np.zeros((n_mels, 0), dtype=np.float32)

    spec = np.fft.rfft(frames * _periodic_hann(n_fft), n=n_fft, axis=1)
    power = (np.abs(spec) ** 2).astype(np.float64)
    fb = mel_filterbank(sr, n_fft, n_mels).astype(np.float64)
    return (fb @ power.T).astype(np.float32)


def melspectrogram_librosa(x, sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS):
    """Compute a power mel-spectrogram with librosa, pinned to reflect padding like the numpy path.

    Args:
        x: 1-D waveform.
        sr: Sample rate in Hz.
        n_fft: FFT size.
        hop_length: Hop size in samples between frames.
        n_mels: Number of mel bands.

    Returns:
        float32 array of shape (n_mels, n_frames).
    """
    return librosa.feature.melspectrogram(
        y=x.astype(np.float32), sr=sr, n_fft=n_fft, hop_length=hop_length,
        n_mels=n_mels, fmin=FMIN, power=2.0, center=True, htk=False, norm="slaney",
        pad_mode="reflect",
    ).astype(np.float32)


def melspectrogram(x, sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS):
    """Compute a power mel-spectrogram using the active backend.

    Args:
        x: 1-D waveform.
        sr: Sample rate in Hz.
        n_fft: FFT size.
        hop_length: Hop size in samples between frames.
        n_mels: Number of mel bands.

    Returns:
        float32 array of shape (n_mels, n_frames).
    """
    if _BACKEND == "librosa":
        return melspectrogram_librosa(x, sr, n_fft, hop_length, n_mels)
    return melspectrogram_numpy(x, sr, n_fft, hop_length, n_mels)


def power_to_db(mel, top_db=TOP_DB):
    """Convert a power spectrogram to dB relative to its own max, like librosa's ref=np.max.

    Args:
        mel: Power mel-spectrogram.
        top_db: Dynamic range floor below the max, in dB.

    Returns:
        Array the same shape as mel, in dB, floored at -top_db.
    """
    mel = np.maximum(mel, 1e-12)
    ref = float(np.max(mel)) if mel.size else 1e-12
    return np.maximum(10.0 * np.log10(mel / ref), -top_db)


def resize_time_axis(img, target_frames):
    """Linearly resample an image's time axis to a fixed number of frames.

    Args:
        img: 2-D array (n_mels, n_frames).
        target_frames: Desired number of columns after resampling.

    Returns:
        Array of shape (n_mels, target_frames); all zeros if img has no frames.
    """
    n_mels, n_frames = img.shape
    if n_frames == target_frames:
        return img
    if n_frames == 0:
        return np.zeros((n_mels, target_frames), dtype=img.dtype)
    src = np.linspace(0.0, 1.0, n_frames)
    dst = np.linspace(0.0, 1.0, target_frames)
    out = np.empty((n_mels, target_frames), dtype=np.float32)
    for i in range(n_mels):
        out[i] = np.interp(dst, src, img[i])
    return out


def normalize_01(img):
    """Rescale an array to [0, 1] by its own min and max.

    Args:
        img: Input array.

    Returns:
        float32 array the same shape as img; all zeros if img is nearly constant.
    """
    lo, hi = float(img.min()), float(img.max())
    if hi - lo < 1e-9:
        return np.zeros_like(img, dtype=np.float32)
    return ((img - lo) / (hi - lo)).astype(np.float32)


def clip_to_logmel_image(x, sr):
    """Convert a waveform to a normalized 64x64 log-mel spectrogram image.

    Args:
        x: 1-D waveform.
        sr: Sample rate in Hz.

    Returns:
        float32 array of shape (N_MELS, IMG_SIZE) in [0, 1].
    """
    db = power_to_db(melspectrogram(x, sr))
    return normalize_01(resize_time_axis(db, IMG_SIZE))


# ----------------------------------------------------------------------------
# Augmentation
# ----------------------------------------------------------------------------
def time_shift(x, max_frac=TIME_SHIFT_FRAC, rng=None):
    """Shift an array along its last axis by a random amount, zero-filling instead of wrapping.

    Args:
        x: Waveform (1-D) or spectrogram image (2-D); the last axis is time.
        max_frac: Maximum shift magnitude, as a fraction of the last axis length.
        rng: numpy Generator to draw the shift from; a fresh default_rng() if None.

    Returns:
        Shifted copy of x, same shape and dtype.
    """
    rng = rng or np.random.default_rng()
    n = x.shape[-1]
    max_shift = int(round(max_frac * n))
    if max_shift == 0:
        return x.copy()
    shift = int(rng.integers(-max_shift, max_shift + 1))

    out = np.zeros_like(x)
    if shift >= 0:
        out[..., shift:] = x[..., :n - shift]
    else:
        out[..., :n + shift] = x[..., -shift:]
    return out


def mask_width(frac, length):
    """Return the SpecAugment mask width for one axis, at least one bin.

    Args:
        frac: Mask width as a fraction of the axis length.
        length: Axis length in bins.

    Returns:
        Mask width in bins.
    """
    return max(1, int(round(frac * length)))


def _mask_starts(length, width, n_masks, rng):
    """Draw random start positions for masks of a given width along one axis.

    Args:
        length: Axis length in bins.
        width: Mask width in bins.
        n_masks: Number of masks.
        rng: numpy Generator to draw positions from.

    Returns:
        List of n_masks start indices.
    """
    return [int(rng.integers(0, max(1, length - width + 1))) for _ in range(n_masks)]


def spec_augment(img, n_masks=SPECAUG_MASKS_PER_AXIS, frac=SPECAUG_FRAC, rng=None):
    """Apply SpecAugment frequency and time masks, filling each masked band with the image mean.

    Args:
        img: 2-D array (n_mels, n_frames).
        n_masks: Number of masks applied along each axis.
        frac: Width of each mask, as a fraction of that axis's length.
        rng: numpy Generator to draw mask positions from; a fresh default_rng() if None.

    Returns:
        A masked copy of img.
    """
    rng = rng or np.random.default_rng()
    out = img.copy()
    n_mels, n_frames = out.shape
    mean_val = float(out.mean())

    freq_w = mask_width(frac, n_mels)
    for f0 in _mask_starts(n_mels, freq_w, n_masks, rng):
        out[f0:f0 + freq_w, :] = mean_val

    time_w = mask_width(frac, n_frames)
    for t0 in _mask_starts(n_frames, time_w, n_masks, rng):
        out[:, t0:t0 + time_w] = mean_val
    return out


# ----------------------------------------------------------------------------
# Dataset building
# ----------------------------------------------------------------------------
def _read_clip_wav(path):
    """Read a clip WAV file with isolate_keystrokes.read_wav, which also handles float WAVs.

    Args:
        path: Path to the WAV file.

    Returns:
        Tuple (x, sr): waveform and sample rate.
    """
    import isolate_keystrokes as ik
    return ik.read_wav(path)


def _group_clip_paths_by_label(clips_dir):
    """Find every <label>_NN.wav under clips_dir, at any depth, and group the paths by label.

    Args:
        clips_dir: Root directory to scan.

    Returns:
        Dict mapping label name to a sorted list of clip paths.
    """
    groups = {}
    for p in sorted(glob.glob(os.path.join(clips_dir, "**", "*.wav"), recursive=True)):
        label = os.path.splitext(os.path.basename(p))[0].rsplit("_", 1)[0]
        groups.setdefault(label, []).append(p)
    return groups


def _check_sample_rate(path, sr, common_sr):
    """Check a clip's sample rate against the pool's, since mixed rates would skew the mel axis.

    Args:
        path: Clip path, for the error message.
        sr: The clip's sample rate in Hz.
        common_sr: The pool's sample rate so far, or None before the first clip.

    Returns:
        The pool's sample rate.

    Raises:
        ValueError: If sr differs from common_sr.
    """
    if common_sr is not None and sr != common_sr:
        raise ValueError(
            f"sample rate mismatch: {path} is {sr} Hz, expected {common_sr} Hz "
            "(mixing sample rates would poison the mel frequency axis)"
        )
    return sr


def build_dataset(clips_dir):
    """Featurize every <label>_NN.wav under clips_dir, scanning recursively so sessions accumulate.

    Args:
        clips_dir: Root directory to scan for clip WAV files.

    Returns:
        Tuple (X, Y, labels): X is float32 (N, 64, 64) in [0, 1], Y is
        int64 (N,) indices into labels, and labels is the sorted list of
        label names found.

    Raises:
        ValueError: If clips_dir has no clips, or the clips have mixed sample rates.
    """
    groups = _group_clip_paths_by_label(clips_dir)
    labels = sorted(groups)
    if not labels:
        raise ValueError(f"no clips found in {clips_dir}")

    images, targets = [], []
    common_sr = None
    for label_idx, label in enumerate(labels):
        for path in groups[label]:
            x, sr = _read_clip_wav(path)
            common_sr = _check_sample_rate(path, sr, common_sr)
            images.append(clip_to_logmel_image(x, sr))
            targets.append(label_idx)

    return np.stack(images).astype(np.float32), np.array(targets, dtype=np.int64), labels


def save_dataset(out_path, X, Y, labels):
    """Save a featurized dataset to a single .npz file.

    Args:
        out_path: Output .npz path.
        X: Images, float32 (N, 64, 64).
        Y: Labels, int64 (N,).
        labels: Ordered list of class names.
    """
    np.savez(out_path, X=X, Y=Y, labels=np.array(labels))


def load_dataset(path):
    """Load a dataset saved by save_dataset.

    Args:
        path: Path to a dataset .npz file.

    Returns:
        Tuple (X, Y, labels): X is float32 (N, 64, 64), Y is int64 (N,),
        and labels is a list of class names.
    """
    data = np.load(path, allow_pickle=False)
    return data["X"], data["Y"], [str(l) for l in data["labels"]]


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def build_parser():
    """Build the argument parser for the dataset-building CLI.

    Returns:
        Configured argparse.ArgumentParser.
    """
    p = argparse.ArgumentParser(description="Build a mel-spectrogram dataset from clips/<label>_NN.wav.")
    p.add_argument("--clips-dir", default="training_clips",
                   help="input directory of clips, scanned recursively (default: training_clips)")
    p.add_argument("--out", default="dataset.npz", help="output .npz path (default: dataset.npz)")
    return p


def main(argv=None):
    """Build a dataset from a clips directory and print the per-label counts.

    Args:
        argv: Argument list to parse; defaults to sys.argv when None.

    Returns:
        Process exit code: 0 on success, 2 if the clips directory does not exist.
    """
    args = build_parser().parse_args(argv)
    print(f"mel backend: {_BACKEND}")

    if not os.path.isdir(args.clips_dir):
        print(f"error: clips dir not found: {args.clips_dir}", file=sys.stderr)
        return 2

    X, Y, labels = build_dataset(args.clips_dir)
    save_dataset(args.out, X, Y, labels)

    print(f"built dataset: {X.shape[0]} clips, {len(labels)} classes -> {args.out}")
    for i, label in enumerate(labels):
        print(f"  {label:>6}: {int(np.sum(Y == i)):3d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
