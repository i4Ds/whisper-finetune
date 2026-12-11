"""On-the-fly acoustic degradation for clean training corpora.

Clean studio/podcast speech is made to sound like real-world recordings with a
p-gated chain of four acoustic levers, applied in this order:

1. reverb with *measured* room impulse responses (e.g. the MIT IR Survey,
   see ``scripts/download_mit_irs.py``),
2. optional background room tone mixed in at a random SNR,
3. a turn-level gain drop that imitates a speaker far from the microphone,
4. clipping distortion.

A ``clean`` fraction of samples bypasses the whole chain.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

DEFAULT_IR_DIR = "assets/audio_degradation/irs_mid"


@dataclass(frozen=True)
class DegradationGates:
    """Probability of each stage. ``clean`` is the chance to skip everything."""

    clean: float = 0.25
    reverb: float = 0.8
    far_speaker: float = 0.3
    room_tone: float = 0.8
    clipping: float = 0.25


def turn_level_gain(
    audio: np.ndarray,
    rng: np.random.Generator,
    drop_db: float = 12.0,
    far_fraction: float = 0.4,
    turn_seconds: tuple[float, float] = (3.0, 8.0),
    sample_rate: int = 16_000,
) -> np.ndarray:
    """Attenuate a random subset of 3--8 second turns to model a distant speaker."""
    output = np.asarray(audio, dtype=np.float32).copy()
    gain = 10 ** (-drop_db / 20)
    offset = 0
    while offset < len(output):
        turn_length = int(rng.uniform(*turn_seconds) * sample_rate)
        if rng.random() < far_fraction:
            output[offset : offset + turn_length] *= gain
        offset += turn_length
    return output


def _require_wavs(path: Path, what: str) -> None:
    if not path.is_dir() or not any(path.glob("*.wav")):
        raise FileNotFoundError(
            f"{what} directory {path} does not exist or contains no .wav files. "
            "Run `python scripts/download_mit_irs.py` for the impulse responses."
        )


class FinalRecipeDegradation:
    """Apply the p-gated degradation chain to a 16 kHz mono waveform."""

    def __init__(
        self,
        ir_dir: str | Path,
        room_tone_dir: Optional[str | Path] = None,
        gates: DegradationGates = DegradationGates(),
        min_snr_db: float = 5.0,
        max_snr_db: float = 15.0,
        far_speaker_drop_db: float = 12.0,
        far_turn_fraction: float = 0.4,
        min_turn_seconds: float = 3.0,
        max_turn_seconds: float = 8.0,
    ) -> None:
        from audiomentations import AddBackgroundNoise, ApplyImpulseResponse, ClippingDistortion

        ir_path = Path(ir_dir)
        _require_wavs(ir_path, "Impulse-response")

        self.gates = gates
        self.far_speaker_drop_db = far_speaker_drop_db
        self.far_turn_fraction = far_turn_fraction
        self.turn_seconds = (min_turn_seconds, max_turn_seconds)
        self.reverb = ApplyImpulseResponse(ir_path=str(ir_path), p=1.0)
        if room_tone_dir is not None:
            room_tone_path = Path(room_tone_dir)
            _require_wavs(room_tone_path, "Room-tone")
            self.room_tone = AddBackgroundNoise(
                sounds_path=str(room_tone_path),
                min_snr_db=min_snr_db,
                max_snr_db=max_snr_db,
                p=1.0,
            )
        else:
            self.room_tone = None
        self.clipping = ClippingDistortion(
            min_percentile_threshold=5,
            max_percentile_threshold=10,
            p=1.0,
        )

    def __call__(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        if sample_rate != 16_000:
            raise ValueError(f"Audio degradation requires 16 kHz audio, got {sample_rate} Hz")

        # Derive the NumPy generator from Python's worker-seeded RNG. Audiomentations
        # uses the global RNGs itself, like the repository's other augmentations.
        rng = np.random.default_rng(random.randrange(2**32))
        output = np.asarray(samples, dtype=np.float32)
        gates = self.gates
        if rng.random() < gates.clean:
            return output

        if rng.random() < gates.reverb:
            output = self.reverb(samples=output, sample_rate=sample_rate)
        if rng.random() < gates.room_tone and self.room_tone is not None:
            output = self.room_tone(samples=output, sample_rate=sample_rate)
        if rng.random() < gates.far_speaker:
            output = turn_level_gain(
                output,
                rng,
                drop_db=self.far_speaker_drop_db,
                far_fraction=self.far_turn_fraction,
                turn_seconds=self.turn_seconds,
                sample_rate=sample_rate,
            )
        if rng.random() < gates.clipping:
            output = self.clipping(samples=output, sample_rate=sample_rate)
        return np.asarray(output, dtype=np.float32)


def _resolve_dirs(config: dict) -> tuple[str, Optional[str]]:
    """Return (ir_dir, room_tone_dir) from the config.

    ``ir_dir`` / ``room_tone_dir`` are preferred. The older ``assets_dir`` layout
    (``<assets_dir>/irs_mid`` and optional ``<assets_dir>/roomtone``) still works.
    """
    assets_dir = config.get("assets_dir")
    ir_dir = config.get("ir_dir")
    room_tone_dir = config.get("room_tone_dir")
    if assets_dir is not None:
        ir_dir = ir_dir or str(Path(assets_dir) / "irs_mid")
        legacy_room_tone = Path(assets_dir) / "roomtone"
        if room_tone_dir is None and legacy_room_tone.is_dir():
            room_tone_dir = str(legacy_room_tone)
    return ir_dir or DEFAULT_IR_DIR, room_tone_dir


def get_final_recipe_degradation(config: dict) -> FinalRecipeDegradation:
    """Build the recipe from the ``augmentation.audio_augment.final_recipe`` config."""
    gates_config = config.get("gates") or {}
    gates = DegradationGates(
        clean=float(gates_config.get("clean", 0.25)),
        reverb=float(gates_config.get("reverb", 0.8)),
        far_speaker=float(gates_config.get("far_speaker", 0.3)),
        room_tone=float(gates_config.get("room_tone", 0.8)),
        clipping=float(gates_config.get("clipping", 0.25)),
    )
    invalid = {name: value for name, value in vars(gates).items() if not 0.0 <= value <= 1.0}
    if invalid:
        raise ValueError(f"Audio degradation gates must be between 0 and 1, got {invalid}")

    ir_dir, room_tone_dir = _resolve_dirs(config)
    if room_tone_dir is None and gates.room_tone > 0:
        print("Audio degradation: no room_tone_dir configured, the room-tone stage is disabled.")

    return FinalRecipeDegradation(
        ir_dir=ir_dir,
        room_tone_dir=room_tone_dir,
        gates=gates,
        min_snr_db=float(config.get("min_snr_db", 5.0)),
        max_snr_db=float(config.get("max_snr_db", 15.0)),
        far_speaker_drop_db=float(config.get("far_speaker_drop_db", 12.0)),
        far_turn_fraction=float(config.get("far_turn_fraction", 0.4)),
        min_turn_seconds=float(config.get("min_turn_seconds", 3.0)),
        max_turn_seconds=float(config.get("max_turn_seconds", 8.0)),
    )
