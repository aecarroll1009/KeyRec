"""isolate_keystrokes.py -- File 1 of the acoustic-keystroke reproduction pipeline.

Reads <raw-dir>/<label>.wav (one key pressed ~25 times), detects each individual
keystroke with a robust short-time RMS energy envelope, and writes fixed-length
14400-sample clips to <clips-dir>/[<session>/]<label>_NN.wav.

Extraction workflow
--------------------
Every stage is subdivided by session, and the names must match across all three:
    unconverted_raw/day_N/  ->  converted_wavs/day_N/  ->  training_clips/day_N/

1. Record one .m4a per key, ~25 presses, ~1 s apart, into unconverted_raw/day_N/.
   Crop the record/stop finger-taps off each file first.
2. ./tools/convert_recordings.ps1 -Session day_N -> converted_wavs/day_N/<label>.wav
   at 48 kHz. One sample rate for the whole pool; features.py asserts it.
3. Dry-run before writing:

     python tools/isolate_keystrokes.py --auto --dry-run \
            --raw-dir converted_wavs/day_N --expected 25

4. Read the report, then drop --dry-run and add --session day_N to write.
   --raw-dir is not recursive by design: one run extracts one session, so two
   sessions can never be silently merged into one set of clips.

Extraction rules
-----------------
* Never reuse one key's parameters for another. The k that yields exactly 25
  has ranged from 4.5 to 26 across a single 27-file session. A global
  threshold over-detects the loud keys and under-detects the quiet ones.
  --auto searches every file independently; keep it that way.
* Judge a file on coverage, not just the count. Coverage is the fraction of a
  press's energy its clip captures. 25 detections with several clips under
  LOW_COVERAGE is worse than 24 clean ones: a low-coverage clip is mostly
  room noise filed under a real key, and it poisons that class.
* A narrow k window means fragile, not fine. `kwin` is how many grid steps
  yield exactly `expected`. kwin=1 means one noisy press tips the file to
  one fewer or one more detection -- treat that as a recording problem, not
  a tuning success; the file needs re-recording.
* If no k works, the recording is bad. Do not widen the grid to force it.
  Real causes include a contaminating noise burst mid-take, and presses
  tapering to half their initial loudness by the end of the take.
* SNR consistency across keys is a research concern, not just a data one. A
  key recorded at 6x SNR when the rest are at 20x will be the model's worst
  class, and that reads as an acoustic finding when it is really a recording
  artifact. Re-record the outliers.
* Growing the pool requires --session. write_clips(replace=True) deletes
  every clip for a label in its target directory, so extracting a new
  session into an existing session's directory destroys the old clips.
  Sessions in their own subdirectories accumulate, because features.py
  scans recursively.
* Per-key settings land in <clips-dir>/[<session>/]isolation_params.json.
  That file is the extraction record for the write-up -- keep it.

Design constraints
-------------------
* stdlib and numpy only on the core path, so it runs with no third-party
  installs. matplotlib is imported lazily and only when --plot is passed.
* stdlib `wave` cannot read 32-bit float WAV (which phones and ffmpeg emit),
  so this module parses the RIFF header directly and handles 8/16/24/32-bit
  PCM and 32/64-bit float.
* Detection is robust: threshold = median + k*MAD of the energy envelope,
  with rising-edge onsets and a debounce (min-gap) so the decaying tail is
  not re-detected.
* The prominence floor references a high percentile of the envelope rather
  than its max, so one loud bump or thump cannot dominate the max and
  suppress every genuine, quieter keystroke.
"""

import argparse
import json
import os
import re
import struct
import sys
import wave
from collections import namedtuple
from dataclasses import dataclass

import numpy as np

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
CLIP_LEN = 14400            # fixed output clip length, samples (~300 ms @ 48 kHz)
PREROLL = int(0.15 * CLIP_LEN)   # samples kept before the onset so the attack transient is not clipped
FRAME_MS = 10.0             # RMS analysis window
HOP_MS = 5.0                # RMS analysis hop
DEFAULT_K = 5.0             # threshold = median + k * MAD
DEFAULT_MIN_GAP_MS = 350.0  # debounce between successive onsets
DEFAULT_EXPECTED = 25       # presses per key (for the OK/CHECK report)
MIN_PROM_FRAC = 0.2         # a detection's peak must exceed this fraction of the
                            # 99th-percentile envelope level, not of the max
PEAK_PERCENTILE = 99.0      # "typical strong keystroke" reference level
LOW_COVERAGE = 0.75         # auto mode flags clips capturing less than this
                            # fraction of their press's energy


def _ms_to_samples(ms, sr):
    """Convert a duration in milliseconds to a whole number of samples, at least one.

    Args:
        ms: Duration in milliseconds.
        sr: Sample rate, Hz.

    Returns:
        Number of samples.
    """
    return max(1, int(round(ms / 1000.0 * sr)))


def _ms_to_frames(ms, sr, hop):
    """Convert a duration in milliseconds to a whole number of envelope frames, at least one.

    Args:
        ms: Duration in milliseconds.
        sr: Sample rate, Hz.
        hop: Envelope hop size, samples.

    Returns:
        Number of envelope frames.
    """
    return max(1, int(round(ms / 1000.0 * sr / hop)))


# ----------------------------------------------------------------------------
# WAV reading: a RIFF parser, since stdlib `wave` cannot read float WAV
# ----------------------------------------------------------------------------
# (audio_format, bits) -> (numpy dtype, offset, full scale). Format 1 is integer PCM, 3 is IEEE float.
_SAMPLE_FORMATS = {
    (1, 8): ("u1", 128.0, 128.0),       # 8-bit PCM is unsigned, centred at 128
    (1, 16): ("<i2", 0.0, 2.0 ** 15),
    (1, 24): ("int24", 0.0, 2.0 ** 23),
    (1, 32): ("<i4", 0.0, 2.0 ** 31),
    (3, 32): ("<f4", 0.0, 1.0),
    (3, 64): ("<f8", 0.0, 1.0),
}


def _iter_riff_chunks(buf):
    """Yield each chunk in a RIFF/WAVE buffer, clamping a declared size that runs past the end.

    Args:
        buf: Raw bytes of the WAV file.

    Yields:
        Tuples (chunk_id, payload) of bytes.
    """
    pos, n = 12, len(buf)
    while pos + 8 <= n:
        chunk_id = buf[pos:pos + 4]
        (chunk_size,) = struct.unpack_from("<I", buf, pos + 4)
        chunk_size = min(chunk_size, n - (pos + 8))
        yield chunk_id, buf[pos + 8: pos + 8 + chunk_size]
        pos += 8 + chunk_size + (chunk_size & 1)  # chunks are word-aligned


def _parse_fmt_chunk(payload):
    """Read the format code, channel count, sample rate, and bit depth from a fmt chunk.

    Args:
        payload: The fmt chunk's payload bytes.

    Returns:
        Tuple (audio_format, num_channels, sample_rate, bits), with
        WAVE_FORMAT_EXTENSIBLE resolved to its underlying format code.
    """
    audio_format, num_channels, sample_rate, _, _, bits = struct.unpack_from("<HHIIHH", payload, 0)
    if audio_format == 0xFFFE and len(payload) >= 26:
        (audio_format,) = struct.unpack_from("<H", payload, 24)  # first two bytes of the SubFormat GUID
    return audio_format, num_channels, sample_rate, bits


def _parse_riff_chunks(buf, path):
    """Find the format fields and the sample data in a RIFF/WAVE buffer.

    Args:
        buf: Raw bytes of the WAV file.
        path: Source path, used only for error messages.

    Returns:
        Tuple (audio_format, num_channels, sample_rate, bits, data_bytes).

    Raises:
        ValueError: If the file has no fmt chunk or no data chunk.
    """
    fmt = data_bytes = None
    for chunk_id, payload in _iter_riff_chunks(buf):
        if chunk_id == b"fmt ":
            fmt = _parse_fmt_chunk(payload)
        elif chunk_id == b"data":
            data_bytes = payload

    if fmt is None:
        raise ValueError(f"{path}: no fmt chunk")
    if data_bytes is None:
        raise ValueError(f"{path}: no data chunk")
    return (*fmt, data_bytes)


def _int24_samples(data_bytes):
    """Unpack little-endian signed 24-bit integers, dropping a trailing partial sample.

    Args:
        data_bytes: Raw 24-bit sample bytes.

    Returns:
        int32 array of sign-extended samples.
    """
    raw = np.frombuffer(data_bytes, dtype=np.uint8)
    raw = raw[: (len(raw) // 3) * 3].reshape(-1, 3).astype(np.int32)
    val = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
    return np.where(val & 0x800000, val - 0x1000000, val)


def _unsupported_format(audio_format, bits, path):
    """Build the error for a format code or bit depth that _decode_samples cannot read.

    Args:
        audio_format: WAV format code.
        bits: Bits per sample.
        path: Source path, for the message.

    Returns:
        A ValueError naming the unsupported format or bit depth.
    """
    kind = {1: "PCM", 3: "float"}.get(audio_format)
    if kind is None:
        return ValueError(f"{path}: unsupported WAV audio_format {audio_format}")
    return ValueError(f"{path}: unsupported {kind} bit depth {bits}")


def _decode_samples(data_bytes, audio_format, bits, path):
    """Decode raw PCM or float sample bytes to float32 samples in [-1, 1].

    Args:
        data_bytes: Raw bytes from the WAV data chunk.
        audio_format: WAV format code (1 = PCM, 3 = IEEE float).
        bits: Bits per sample.
        path: Source path, used only for error messages.

    Returns:
        1-D float32 array of decoded samples.

    Raises:
        ValueError: If the format and bit-depth combination is unsupported.
    """
    spec = _SAMPLE_FORMATS.get((audio_format, bits))
    if spec is None:
        raise _unsupported_format(audio_format, bits, path)
    dtype, offset, scale = spec
    x = _int24_samples(data_bytes) if dtype == "int24" else np.frombuffer(data_bytes, dtype=dtype)
    return ((x.astype(np.float64) - offset) / scale).astype(np.float32)


def read_wav(path):
    """Load a WAV file as mono float32 samples, averaging channels if there are several.

    Handles PCM 8/16/24/32-bit and IEEE float 32/64-bit, including
    WAVE_FORMAT_EXTENSIBLE.

    Args:
        path: Path to the WAV file.

    Returns:
        Tuple (samples, sample_rate): float32 samples in [-1, 1], and the
        sample rate in Hz.

    Raises:
        ValueError: If the file is not RIFF/WAVE or its format is unsupported.
    """
    with open(path, "rb") as f:
        buf = f.read()
    if buf[0:4] != b"RIFF" or buf[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a RIFF/WAVE file")

    audio_format, num_channels, sample_rate, bits, data_bytes = _parse_riff_chunks(buf, path)
    samples = _decode_samples(data_bytes, audio_format, bits, path)
    if num_channels > 1:
        usable = (len(samples) // num_channels) * num_channels
        samples = samples[:usable].reshape(-1, num_channels).mean(axis=1)
    return samples.astype(np.float32, copy=False), int(sample_rate)


def write_wav(path, x, sample_rate):
    """Write mono float samples as a 16-bit PCM WAV file.

    Args:
        path: Output file path.
        x: Mono samples in [-1, 1].
        sample_rate: Sample rate, Hz.
    """
    x16 = np.round(np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(x16.tobytes())


# ----------------------------------------------------------------------------
# Detection
# ----------------------------------------------------------------------------
def rms_envelope(x, frame, hop):
    """Compute a short-time RMS energy envelope.

    Args:
        x: Mono audio samples.
        frame: Analysis window length, samples.
        hop: Analysis hop length, samples.

    Returns:
        float32 envelope, one value per hop; empty if x is shorter than one frame.
    """
    if len(x) < frame:
        return np.zeros(0, dtype=np.float32)
    n_frames = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]
    env = np.sqrt(np.mean(x[idx].astype(np.float64) ** 2, axis=1))
    return env.astype(np.float32)


def _envelope(x, sr):
    """Compute the RMS envelope at the module's FRAME_MS window and HOP_MS hop.

    Args:
        x: Mono audio samples.
        sr: Sample rate, Hz.

    Returns:
        Tuple (env, hop): the envelope and its hop size in samples.
    """
    hop = _ms_to_samples(HOP_MS, sr)
    return rms_envelope(x, _ms_to_samples(FRAME_MS, sr), hop), hop


def _robust_threshold(env, k):
    """Return the detection threshold median + k * MAD, using the std when the MAD is zero.

    Args:
        env: RMS energy envelope.
        k: Threshold multiplier.

    Returns:
        The threshold.
    """
    med = float(np.median(env))
    mad = float(np.median(np.abs(env - med)))
    if mad <= 1e-12:
        mad = float(np.std(env)) or 1e-9
    return med + k * mad


def detect_onsets(env, hop, sample_rate, k, min_gap_ms):
    """Find rising edges above a robust threshold, skipping min_gap_ms after each so the decay is not re-detected.

    A crossing counts only if the envelope peak within the following gap
    reaches MIN_PROM_FRAC of the PEAK_PERCENTILE level, so one loud
    transient cannot raise the bar above the genuine keystrokes.

    Args:
        env: RMS energy envelope.
        hop: Envelope hop size, samples.
        sample_rate: Sample rate, Hz.
        k: Threshold multiplier: threshold = median + k*MAD.
        min_gap_ms: Minimum gap between onsets, ms.

    Returns:
        Tuple (onsets, threshold): onset sample positions and the threshold used.
    """
    if len(env) == 0:
        return [], 0.0

    threshold = _robust_threshold(env, k)
    min_peak = MIN_PROM_FRAC * float(np.percentile(env, PEAK_PERCENTILE))
    gap = _ms_to_frames(min_gap_ms, sample_rate, hop)

    onsets = []
    i = 0
    while i < len(env):
        if env[i] > threshold and float(env[i:i + gap].max()) >= min_peak:
            onsets.append(i * hop)
            i += gap
        else:
            i += 1
    return onsets, threshold


def extract_clip(x, onset_sample):
    """Cut a CLIP_LEN clip starting PREROLL samples before an onset, zero-padding past the end of x.

    Args:
        x: Full audio signal the onset was detected in.
        onset_sample: Onset position, samples.

    Returns:
        A CLIP_LEN-sample clip.
    """
    start = max(0, min(onset_sample - PREROLL, max(0, len(x) - CLIP_LEN)))
    clip = x[start:start + CLIP_LEN]
    if len(clip) < CLIP_LEN:
        clip = np.concatenate([clip, np.zeros(CLIP_LEN - len(clip), dtype=x.dtype)])
    return clip


# ----------------------------------------------------------------------------
# Analysis and writing
# ----------------------------------------------------------------------------
# Analysis writes nothing, so auto mode can sweep the parameter grid for a file
# and write clips once, after that file's settings are chosen.
@dataclass(slots=True)
class Analysis:
    """The result of one detection pass over a recording.

    Attributes:
        x: Mono audio samples.
        sr: Sample rate, Hz.
        env: RMS energy envelope.
        hop: Envelope hop size, samples.
        onsets: Detected onset sample positions.
        threshold: Detection threshold used.
        k: Threshold multiplier used.
        min_gap_ms: Debounce gap used, ms.
    """

    x: np.ndarray
    sr: int
    env: np.ndarray
    hop: int
    onsets: list
    threshold: float
    k: float
    min_gap_ms: float

    @property
    def n(self):
        """Number of detected onsets."""
        return len(self.onsets)

    def coverage(self, look_ms=800.0):
        """Compute the fraction of each press's noise-subtracted energy that its clip captures.

        A low value means the press rings past the clip, or the onset fired
        early on room noise and the strike sits at the clip's end. The 20th
        percentile of the envelope is taken as the room floor.

        Args:
            look_ms: How far past the clip start to sum each press's total
                energy, ms, if longer than the clip.

        Returns:
            Coverage fraction per onset, in [0, 1].
        """
        if self.n == 0 or len(self.env) == 0:
            return np.zeros(0)

        floor = float(np.percentile(self.env, 20.0))
        power = np.maximum(self.env.astype(np.float64) - floor, 0.0) ** 2
        look = _ms_to_frames(look_ms, self.sr, self.hop)
        clip_frames = max(1, CLIP_LEN // self.hop)

        out = np.empty(self.n, dtype=np.float64)
        for i, onset in enumerate(self.onsets):
            start = max(0, (onset - PREROLL) // self.hop)
            stop = start + clip_frames
            total = float(power[start:max(stop, start + look)].sum())
            out[i] = float(power[start:stop].sum()) / total if total > 0 else 1.0
        return out


def analyze(x, sr, k, min_gap_ms):
    """Run the detector over already-loaded audio without writing anything.

    Args:
        x: Mono audio samples.
        sr: Sample rate, Hz.
        k: Threshold multiplier passed to detect_onsets.
        min_gap_ms: Debounce gap passed to detect_onsets, ms.

    Returns:
        An Analysis with the detection results.
    """
    env, hop = _envelope(x, sr)
    onsets, threshold = detect_onsets(env, hop, sr, k, min_gap_ms)
    return Analysis(x, sr, env, hop, onsets, threshold, k, min_gap_ms)


def analyze_file(wav_path, k, min_gap_ms):
    """Load a WAV file and run the detector over it without writing anything.

    Args:
        wav_path: Path to the WAV file.
        k: Threshold multiplier passed to detect_onsets.
        min_gap_ms: Debounce gap passed to detect_onsets, ms.

    Returns:
        An Analysis with the detection results.
    """
    x, sr = read_wav(wav_path)
    return analyze(x, sr, k, min_gap_ms)


def existing_clips(label, clips_dir):
    """List the clips on disk named exactly <label>_NN.wav, so 'a' never matches 'space_01.wav'.

    Args:
        label: Key label to match.
        clips_dir: Directory to search.

    Returns:
        Sorted list of matching clip paths; empty if clips_dir does not exist.
    """
    if not os.path.isdir(clips_dir):
        return []
    pat = re.compile(r"^" + re.escape(label) + r"_\d+\.wav$")
    return sorted(os.path.join(clips_dir, f) for f in os.listdir(clips_dir) if pat.match(f))


def write_clips(analysis, label, clips_dir, replace=True):
    """Write one <label>_NN.wav clip per detected onset.

    Args:
        analysis: Analysis to write clips from.
        label: Key label used as the clip filename prefix.
        clips_dir: Directory to write clips into, created if missing.
        replace: Delete this label's existing clips first, so a run that
            detects fewer presses leaves no clips from an earlier run.

    Returns:
        Tuple (paths written, number of existing clips removed).
    """
    os.makedirs(clips_dir, exist_ok=True)
    stale = existing_clips(label, clips_dir) if replace else []
    for p in stale:
        os.remove(p)

    written = []
    for i, onset in enumerate(analysis.onsets):
        out = os.path.join(clips_dir, f"{label}_{i:02d}.wav")
        write_wav(out, extract_clip(analysis.x, onset), analysis.sr)
        written.append(out)
    return written, len(stale)


# ----------------------------------------------------------------------------
# Manual mode: fixed settings for every file
# ----------------------------------------------------------------------------
def process_file(wav_path, label, clips_dir, k, min_gap_ms, expected, do_plot):
    """Detect and write clips for one raw WAV file with fixed settings, printing an OK/CHECK line.

    Args:
        wav_path: Path to the raw per-key recording.
        label: Key label.
        clips_dir: Output directory for clips.
        k: Threshold multiplier: threshold = median + k*MAD.
        min_gap_ms: Debounce gap between onsets, ms.
        expected: Expected press count, for the OK/CHECK report.
        do_plot: Save a waveform and envelope PNG.

    Returns:
        Number of onsets detected, which is also the number of clips written.
    """
    a = analyze_file(wav_path, k, min_gap_ms)
    write_clips(a, label, clips_dir, replace=True)

    status = "OK   " if a.n == expected else "CHECK"
    print(f"[{status}] {label:>6}: detected {a.n:3d} / expected {expected:3d}  "
          f"(sr={a.sr}, thr={a.threshold:.5f})")
    if do_plot:
        _plot(label, a, clips_dir)
    return a.n


def _plot(label, a, clips_dir):
    """Save a waveform and envelope PNG for one file, if matplotlib is installed.

    Args:
        label: Key label, used in the title and output filename.
        a: Analysis to plot.
        clips_dir: Directory to save the PNG into.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (--plot skipped: matplotlib not installed)")
        return

    fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    ax[0].plot(np.arange(len(a.x)) / a.sr, a.x, lw=0.4)
    ax[0].set_ylabel("waveform")
    ax[0].set_title(f"{label}: {a.n} detected")
    ax[1].plot(np.arange(len(a.env)) * a.hop / a.sr, a.env, lw=0.6, label="RMS env")
    ax[1].axhline(a.threshold, color="r", ls="--", lw=0.8, label="threshold")
    for onset in a.onsets:
        ax[1].axvline(onset / a.sr, color="g", lw=0.6, alpha=0.6)
    ax[1].set_ylabel("energy")
    ax[1].set_xlabel("time (s)")
    ax[1].legend(loc="upper right", fontsize=8)

    out = os.path.join(clips_dir, f"{label}_envelope.png")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"  plot -> {out}")


def _run_manual_mode(labels, raw_dir, clips_dir, threshold_k, min_gap_ms, expected, do_plot):
    """Process every label with the same fixed detector settings.

    Args:
        labels: Key labels to process.
        raw_dir: Directory containing the raw per-key recordings.
        clips_dir: Output directory for clips.
        threshold_k: Fixed k for threshold = median + k*MAD.
        min_gap_ms: Fixed debounce between onsets, ms.
        expected: Expected press count, for the OK/CHECK report.
        do_plot: Save a waveform and envelope PNG per file.

    Returns:
        Total number of clips written across all labels.
    """
    total = 0
    for label in labels:
        wav_path = os.path.join(raw_dir, f"{label}.wav")
        if not os.path.isfile(wav_path):
            print(f"[MISS ] {label:>6}: {wav_path} not found")
            continue
        total += process_file(wav_path, label, clips_dir,
                              threshold_k, min_gap_ms, expected, do_plot)
    return total


# ----------------------------------------------------------------------------
# Auto mode: tune each file independently to the expected press count
# ----------------------------------------------------------------------------
PARAMS_FILE = "isolation_params.json"

# Recordings differ in mic distance, room noise, and strike force, so k is
# searched per file; the k yielding 25 has ranged from about 4.5 to 26.
AUTO_K_GRID = np.round(np.arange(1.0, 30.01, 0.25), 2)
AUTO_GAP_GRID = (350.0, 450.0, 550.0, 700.0, 850.0, 1000.0)
NARROW_KWIN = 3             # fewer k grid steps than this hitting the target is flagged

TunedFile = namedtuple("TunedFile", "analysis kwin cov n_low note")


def _contiguous_runs(values, step=0.26):
    """Split a sorted list into runs of adjacent grid values.

    Args:
        values: Sorted list of numeric grid values.
        step: Maximum gap between consecutive values to treat as adjacent.

    Returns:
        List of runs, each a list of consecutive adjacent values.
    """
    runs, cur = [], [values[0]]
    for a, b in zip(values, values[1:]):
        if abs(b - a) <= step:
            cur.append(b)
        else:
            runs.append(cur)
            cur = [b]
    runs.append(cur)
    return runs


def tune_file(env, hop, sr, expected, k_grid=AUTO_K_GRID, gap_grid=AUTO_GAP_GRID):
    """Find the smallest min-gap and the most stable k that give exactly `expected` onsets.

    The smallest working gap is preferred because a larger one can hide a
    genuine double press. Among the k values that hit the target, the middle
    of the widest contiguous run is chosen, since an edge value is one noisy
    press away from a different count.

    Args:
        env: RMS energy envelope.
        hop: Envelope hop size, samples.
        sr: Sample rate, Hz.
        expected: Target onset count.
        k_grid: Candidate k values to search.
        gap_grid: Candidate min-gap values to search, ms.

    Returns:
        Tuple (k, min_gap_ms, onsets, threshold, k_window_width), or None if
        no combination on the grid produces exactly `expected` onsets.
    """
    for gap in gap_grid:
        hits = [float(k) for k in k_grid
                if len(detect_onsets(env, hop, sr, float(k), gap)[0]) == expected]
        if not hits:
            continue
        widest = max(_contiguous_runs(hits), key=len)
        k = widest[len(widest) // 2]
        onsets, threshold = detect_onsets(env, hop, sr, k, gap)
        return k, gap, onsets, threshold, len(widest)
    return None


def _closest_achievable_count(env, hop, sr, expected):
    """Find the press count nearest to `expected` that any k in the grid reaches at the smallest gap.

    Args:
        env: RMS energy envelope for the file.
        hop: Envelope hop size, samples.
        sr: Sample rate, Hz.
        expected: Target press count.

    Returns:
        The achievable count closest to `expected`.
    """
    counts = sorted({len(detect_onsets(env, hop, sr, float(k), AUTO_GAP_GRID[0])[0])
                     for k in AUTO_K_GRID})
    return min(counts, key=lambda c: abs(c - expected))


def _review_note(n_low, kwin):
    """Summarize why a tuned file needs review, or return "OK".

    Args:
        n_low: Number of clips below LOW_COVERAGE.
        kwin: Width, in grid steps, of the k window that reached the target.

    Returns:
        "OK", or "CHECK: " followed by the reasons.
    """
    reasons = []
    if n_low:
        reasons.append(f"{n_low} clip(s) under {LOW_COVERAGE:.0%} coverage")
    if kwin < NARROW_KWIN:
        reasons.append(f"narrow k window ({kwin} step{'s' if kwin != 1 else ''})")
    return "CHECK: " + ", ".join(reasons) if reasons else "OK"


def _build_tuned_result(x, sr, env, hop, tuned):
    """Wrap a successful tune_file result in an Analysis with its coverage and review note.

    Args:
        x: Loaded audio samples for the file.
        sr: Sample rate, Hz.
        env: RMS energy envelope for the file.
        hop: Envelope hop size, samples.
        tuned: Result tuple from tune_file.

    Returns:
        A TunedFile with the Analysis, k-window width, coverage array,
        low-coverage count, and review note.
    """
    k, gap, onsets, threshold, kwin = tuned
    a = Analysis(x, sr, env, hop, onsets, threshold, k, gap)
    cov = a.coverage()
    n_low = int((cov < LOW_COVERAGE).sum())
    return TunedFile(a, kwin, cov, n_low, _review_note(n_low, kwin))


def _format_row(label, *cells):
    """Format one row of the auto-mode table.

    Args:
        label: Key label.
        *cells: The k, gap, kwin, n, cov med, cov min, and low cells, then
            the result text.

    Returns:
        The formatted row.
    """
    k, gap, kwin, n, cov_med, cov_min, low, result = cells
    return (f"{label:>6} {k:>7} {gap:>6} {kwin:>5} {n:>4} "
            f"{cov_med:>8} {cov_min:>8} {low:>4}  {result}")


def _tuned_row(label, tf):
    """Format the auto-mode table row for a successfully tuned file.

    Args:
        label: Key label.
        tf: The file's TunedFile.

    Returns:
        The formatted row.
    """
    a, cov = tf.analysis, tf.cov
    return (f"{label:>6} {a.k:7g} {a.min_gap_ms:6.0f} {tf.kwin:5d} {a.n:4d} "
            f"{np.median(cov):7.0%} {cov.min():7.0%} {tf.n_low:4d}  {tf.note}")


def _tune_label(label, wav_path, expected):
    """Load and tune one key's recording and print its table row.

    Args:
        label: Key label.
        wav_path: Path to the raw recording.
        expected: Target press count.

    Returns:
        Tuple (tuned_file, failure): a TunedFile and None on success, or
        None and the failure reason.
    """
    if not os.path.isfile(wav_path):
        print(f"{label:>6}  {'MISSING':>50}")
        return None, "file not found"

    x, sr = read_wav(wav_path)
    env, hop = _envelope(x, sr)
    tuned = tune_file(env, hop, sr, expected)
    if tuned is None:
        near = _closest_achievable_count(env, hop, sr, expected)
        print(_format_row(label, *["-"] * 7, f"FAILED: never {expected} (closest {near})"))
        return None, f"no setting yields {expected}; closest {near}"

    tf = _build_tuned_result(x, sr, env, hop, tuned)
    print(_tuned_row(label, tf))
    return tf, None


def _params_record(tf, expected, wav_path):
    """Build the isolation_params.json entry recording one key's chosen settings and coverage.

    Args:
        tf: The key's TunedFile.
        expected: Target press count for this session.
        wav_path: Path to the source raw recording.

    Returns:
        A JSON-serializable dict.
    """
    a = tf.analysis
    return {
        "threshold_k": a.k,
        "min_gap_ms": a.min_gap_ms,
        "expected": int(expected),
        "detected": a.n,
        "k_window_steps": tf.kwin,
        "sample_rate": a.sr,
        "source": os.path.basename(wav_path),
        "coverage_median": round(float(np.median(tf.cov)), 4),
        "coverage_min": round(float(tf.cov.min()), 4),
        "clips_below_coverage": tf.n_low,
    }


def _print_auto_header(n_files, expected, dry_run):
    """Print the auto-mode banner and table header.

    Args:
        n_files: Number of files to tune.
        expected: Target press count.
        dry_run: Whether nothing will be written.
    """
    hdr = _format_row("key", "k", "gap", "kwin", "n", "cov med", "cov min", "low", "result")
    print(f"\nauto-tuning {n_files} file(s) to exactly {expected} presses each"
          + ("  [DRY RUN -- nothing will be written]" if dry_run else ""))
    print(hdr)
    print("-" * len(hdr))


def _print_label_list(title, items):
    """Print a titled list of (label, text) pairs, or nothing if the list is empty.

    Args:
        title: Heading printed before the count.
        items: List of (label, text) tuples.
    """
    if items:
        print(f"\n{title} ({len(items)}):")
        for label, text in items:
            print(f"  {label:>6}: {text}")


def _report_auto_summary(clips_dir, dry_run, ok, flagged, failed, saved):
    """Print the end-of-run summary for auto mode and save the per-key parameters.

    Args:
        clips_dir: Directory clips were written into, session included.
        dry_run: Whether this was a dry run.
        ok: List of (label, clips_written, clips_removed) for written files.
        flagged: List of (label, note) for files that need review.
        failed: List of (label, reason) for files that could not be tuned.
        saved: Per-key settings dict to write to isolation_params.json.

    Returns:
        Exit code: 1 if any file failed, 0 otherwise.
    """
    print()
    if not dry_run and ok:
        path = _save_params(clips_dir, saved)
        total = sum(n for _, n, _ in ok)
        replaced = sum(r for _, _, r in ok)
        print(f"wrote {total} clips for {len(ok)} key(s) to {clips_dir}/"
              + (f" (replaced {replaced} existing)" if replaced else ""))
        print(f"per-key parameters recorded in {path}")
    _print_label_list("flagged for review", flagged)
    _print_label_list("FAILED", failed)
    return 1 if failed else 0


def auto_session(labels, raw_dir, clips_dir, expected, dry_run=False, session=None):
    """Tune every raw file to `expected` presses independently, then write its clips.

    Args:
        labels: Key labels to process, each backed by <raw_dir>/<label>.wav.
        raw_dir: Directory containing the raw per-key recordings.
        clips_dir: Base output directory for clips.
        expected: Target press count per key.
        dry_run: Report tuning results for every file but write nothing.
        session: Subdirectory of clips_dir to write into, so a new recording
            session adds to the pool instead of replacing an earlier one.

    Returns:
        Exit code: 1 if any file failed to tune, 0 otherwise.
    """
    if session:
        clips_dir = os.path.join(clips_dir, session)
    saved = _load_params(clips_dir)
    ok, failed, flagged = [], [], []

    _print_auto_header(len(labels), expected, dry_run)
    for label in labels:
        wav_path = os.path.join(raw_dir, f"{label}.wav")
        tf, failure = _tune_label(label, wav_path, expected)
        if failure:
            failed.append((label, failure))
            continue
        if tf.note != "OK":
            flagged.append((label, tf.note))
        if not dry_run:
            written, removed = write_clips(tf.analysis, label, clips_dir, replace=True)
            saved[label] = _params_record(tf, expected, wav_path)
            ok.append((label, len(written), removed))

    return _report_auto_summary(clips_dir, dry_run, ok, flagged, failed, saved)


def _load_params(clips_dir):
    """Load previously saved per-key settings, if any.

    Args:
        clips_dir: Directory containing isolation_params.json.

    Returns:
        The saved settings dict, or {} if none exists or it cannot be read.
    """
    path = os.path.join(clips_dir, PARAMS_FILE)
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            print(f"  (could not read {path}; starting fresh)")
    return {}


def _save_params(clips_dir, params):
    """Write per-key settings to isolation_params.json.

    Args:
        clips_dir: Directory to write into, created if missing.
        params: Settings dict to serialize.

    Returns:
        Path to the written file.
    """
    os.makedirs(clips_dir, exist_ok=True)
    path = os.path.join(clips_dir, PARAMS_FILE)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, sort_keys=True)
    return path


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def build_parser():
    """Build the argument parser for the extraction CLI.

    Returns:
        A configured argparse.ArgumentParser.
    """
    p = argparse.ArgumentParser(description="Isolate individual keystrokes from raw/<label>.wav recordings.")
    p.add_argument("--raw-dir", default="raw", help="input directory of <label>.wav files (default: raw)")
    p.add_argument("--clips-dir", default="training_clips",
                   help="output directory for clips (default: training_clips)")
    p.add_argument("--only", default=None, help="process only this label (e.g. --only a)")
    p.add_argument("--threshold-k", type=float, default=DEFAULT_K, help="threshold = median + k*MAD (default: %(default)s)")
    p.add_argument("--min-gap-ms", type=float, default=DEFAULT_MIN_GAP_MS, help="debounce between onsets, ms (default: %(default)s)")
    p.add_argument("--expected", type=int, default=DEFAULT_EXPECTED, help="expected presses per key for OK/CHECK (default: %(default)s)")
    p.add_argument("--plot", action="store_true", help="save a waveform+envelope PNG per file (needs matplotlib)")
    p.add_argument("--auto", action="store_true",
                   help="tune each file independently until it yields exactly --expected "
                        "detections, then write its clips. Per-key settings are recorded in "
                        "clips/" + PARAMS_FILE + ". Ignores --threshold-k/--min-gap-ms.")
    p.add_argument("--dry-run", action="store_true",
                   help="with --auto: report the tuning result for every file but write nothing")
    p.add_argument("--session", default=None,
                   help="with --auto: write into <clips-dir>/<session>/ so a new recording "
                        "session adds to the pool. features.py scans recursively, so every "
                        "session is included; without this a re-extract replaces the old clips.")
    return p


def _discover_labels(raw_dir):
    """List the labels of the .wav files directly inside raw_dir, without recursing.

    Args:
        raw_dir: Directory to scan.

    Returns:
        Sorted list of file names without the .wav extension.
    """
    return sorted(os.path.splitext(f)[0] for f in os.listdir(raw_dir)
                  if f.lower().endswith(".wav"))


def _print_no_labels_diagnostic(raw_dir):
    """Report that raw_dir has no top-level .wav files and suggest a session subfolder if it has any.

    Args:
        raw_dir: Directory that was scanned.
    """
    subs = []
    if os.path.isdir(raw_dir):
        subs = sorted(d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d)))
    print(f"no .wav files directly in {raw_dir}", file=sys.stderr)
    if subs:
        print(f"  it contains session subfolder(s): {', '.join(subs)}", file=sys.stderr)
        print(f"  point --raw-dir at one, e.g.:\n"
              f"    --raw-dir {os.path.join(raw_dir, subs[-1])} "
              f"--session {subs[-1]}", file=sys.stderr)


def main(argv=None):
    """Parse command-line arguments and run auto or manual extraction.

    Args:
        argv: Argument list to parse, or None to use sys.argv.

    Returns:
        Process exit code: 0 on success, 1 if no labels were found or a
        file failed to tune, 2 if the raw directory does not exist.
    """
    args = build_parser().parse_args(argv)

    if args.only is not None:
        labels = [args.only]
    elif not os.path.isdir(args.raw_dir):
        print(f"error: raw dir not found: {args.raw_dir}", file=sys.stderr)
        return 2
    else:
        labels = _discover_labels(args.raw_dir)

    if not labels:
        _print_no_labels_diagnostic(args.raw_dir)
        return 1

    if args.auto:
        return auto_session(labels, args.raw_dir, args.clips_dir,
                            args.expected, dry_run=args.dry_run, session=args.session)

    total = _run_manual_mode(labels, args.raw_dir, args.clips_dir,
                             args.threshold_k, args.min_gap_ms, args.expected, args.plot)
    print(f"done: {total} clips written to {args.clips_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
