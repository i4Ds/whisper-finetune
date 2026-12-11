"""Download measured room impulse responses for the audio-degradation augmentation.

Source: the MIT Acoustical Reverberation Scene Statistics Survey
(Traer & McDermott, 2016, PNAS), 271 impulse responses measured in everyday
spaces: https://mcdermottlab.mit.edu/Reverb/IR_Survey.html

Each IR is decoded to 16 kHz mono, trimmed to start 2 ms before its direct
peak, its T60 estimated with the Schroeder integral (T20 slope extrapolated to
-60 dB), cut at min(2 s, 1.5 * T60) and peak-normalised. Only IRs whose T60
falls in [--t60-min, --t60-max) are kept (default 0.45-0.9 s, mid-sized rooms).
File names carry the T60 in milliseconds, e.g. ``0456ms_h163_Bathroom_1txts.wav``.

    python scripts/download_mit_irs.py                       # -> assets/audio_degradation/irs_mid
    python scripts/download_mit_irs.py --out my_irs --t60-min 0.3 --t60-max 1.2
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
MIT_IR_URL = "https://mcdermottlab.mit.edu/Reverb/IRMAudio/Audio.zip"
DEFAULT_OUT = "assets/audio_degradation/irs_mid"


def schroeder_t60(ir: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """Estimate T60 from the -5 to -25 dB slope of the Schroeder decay curve."""
    energy = ir.astype(np.float64) ** 2
    decay = np.cumsum(energy[::-1])[::-1]
    decay_db = 10 * np.log10(decay / (decay[0] + 1e-30) + 1e-30)
    i5, i25 = int(np.argmax(decay_db <= -5)), int(np.argmax(decay_db <= -25))
    if i25 <= i5:
        return float("nan")
    slope_db_per_sample = (decay_db[i25] - decay_db[i5]) / (i25 - i5)
    return float(-60 / slope_db_per_sample / sample_rate)


def prepare_ir(ir: np.ndarray, t60_min: float, t60_max: float, sample_rate: int = SAMPLE_RATE):
    """Trim, filter by T60 and normalise one IR. Returns (ir, t60) or None if rejected."""
    if len(ir) < sample_rate // 10:
        return None
    peak = int(np.argmax(np.abs(ir)))
    ir = ir[max(0, peak - int(0.002 * sample_rate)) :]
    t60 = schroeder_t60(ir, sample_rate)
    if not (t60_min <= t60 < t60_max):
        return None
    ir = ir[: int(sample_rate * min(2.0, t60 * 1.5))]
    ir = ir / (np.abs(ir).max() + 1e-12)
    return ir.astype(np.float32), t60


def download(url: str, target: Path) -> None:
    print(f"Downloading {url} ...")
    with urllib.request.urlopen(url, timeout=300) as response, open(target, "wb") as f:
        shutil.copyfileobj(response, f)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"output directory (default: {DEFAULT_OUT})")
    parser.add_argument("--t60-min", type=float, default=0.45, help="minimum T60 in seconds (inclusive)")
    parser.add_argument("--t60-max", type=float, default=0.9, help="maximum T60 in seconds (exclusive)")
    parser.add_argument("--zip", type=Path, help="use an already downloaded Audio.zip instead of downloading")
    args = parser.parse_args(argv)

    import librosa
    import soundfile as sf

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        zip_path = args.zip
        if zip_path is None:
            zip_path = Path(tmp) / "Audio.zip"
            download(MIT_IR_URL, zip_path)

        kept = 0
        with zipfile.ZipFile(zip_path) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith(".wav") and "__MACOSX" not in n]
            for name in names:
                extracted = Path(archive.extract(name, tmp))
                try:
                    ir, _ = librosa.load(extracted, sr=SAMPLE_RATE, mono=True, duration=4.0)
                except Exception as exc:  # a broken file should not stop the whole run
                    print(f"Skipping {name}: {exc}", file=sys.stderr)
                    continue
                prepared = prepare_ir(ir, args.t60_min, args.t60_max)
                if prepared is None:
                    continue
                ir, t60 = prepared
                stem = Path(name).stem.replace(" ", "_")[:40]
                sf.write(out / f"{int(t60 * 1000):04d}ms_{stem}.wav", ir, SAMPLE_RATE, subtype="PCM_16")
                kept += 1

    print(f"Kept {kept} of {len(names)} IRs with T60 in [{args.t60_min}, {args.t60_max}) s -> {out}")
    return 0 if kept else 1


if __name__ == "__main__":
    sys.exit(main())
