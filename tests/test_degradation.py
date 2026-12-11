import numpy as np
import pytest

from whisper_finetune.model import degradation


class _FakeRng:
    def __init__(self):
        # clean bypass, followed by reverb, room tone, far-speaker and clipping gates
        self.values = iter([0.5, 0.0, 0.0, 0.0, 0.0])

    def random(self):
        return next(self.values)


class _MarkerTransform:
    def __init__(self, marker, calls):
        self.marker = marker
        self.calls = calls

    def __call__(self, samples, sample_rate):
        self.calls.append(self.marker)
        return samples


def test_final_recipe_uses_measured_chain_order_without_tail(monkeypatch):
    calls = []
    recipe = degradation.FinalRecipeDegradation.__new__(degradation.FinalRecipeDegradation)
    recipe.gates = degradation.DegradationGates(
        clean=0.0,
        reverb=1.0,
        room_tone=1.0,
        far_speaker=1.0,
        clipping=1.0,
    )
    recipe.far_speaker_drop_db = 12.0
    recipe.far_turn_fraction = 0.4
    recipe.turn_seconds = (3.0, 8.0)
    recipe.reverb = _MarkerTransform("reverb", calls)
    recipe.room_tone = _MarkerTransform("room-tone", calls)
    recipe.clipping = _MarkerTransform("clipping", calls)

    monkeypatch.setattr(degradation.np.random, "default_rng", lambda *_: _FakeRng())
    monkeypatch.setattr(
        degradation,
        "turn_level_gain",
        lambda audio, *args, **kwargs: calls.append("far-speaker") or audio,
    )

    output = recipe(np.zeros(16_000, dtype=np.float32), sample_rate=16_000)

    assert calls == ["reverb", "room-tone", "far-speaker", "clipping"]
    assert output.dtype == np.float32


def test_final_recipe_clean_fraction_bypasses_every_effect(monkeypatch):
    recipe = degradation.FinalRecipeDegradation.__new__(degradation.FinalRecipeDegradation)
    recipe.gates = degradation.DegradationGates(clean=1.0)
    monkeypatch.setattr(degradation.np.random, "default_rng", lambda *_: _FakeRng())
    audio = np.ones(100, dtype=np.float32)

    assert recipe(audio, sample_rate=16_000) is audio


def _write_ir_dir(path, count=2, sample_rate=16_000):
    import soundfile as sf

    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(count):
        decay = np.exp(-np.arange(sample_rate // 2) / 1500.0)
        sf.write(path / f"ir_{i}.wav", (rng.standard_normal(len(decay)) * decay).astype(np.float32), sample_rate)
    return path


def test_config_uses_ir_dir_and_disables_missing_room_tone(tmp_path):
    ir_dir = _write_ir_dir(tmp_path / "irs")
    recipe = degradation.get_final_recipe_degradation({"ir_dir": str(ir_dir)})

    assert recipe.room_tone is None
    assert recipe.gates == degradation.DegradationGates()


def test_config_supports_legacy_assets_dir_layout(tmp_path):
    _write_ir_dir(tmp_path / "irs_mid")
    _write_ir_dir(tmp_path / "roomtone")

    assert degradation._resolve_dirs({"assets_dir": str(tmp_path)}) == (
        str(tmp_path / "irs_mid"),
        str(tmp_path / "roomtone"),
    )
    assert degradation.get_final_recipe_degradation({"assets_dir": str(tmp_path)}).room_tone is not None


def test_missing_ir_dir_points_to_download_script(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_mit_irs.py"):
        degradation.get_final_recipe_degradation({"ir_dir": str(tmp_path / "missing")})


def test_invalid_gate_probability_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="between 0 and 1"):
        degradation.get_final_recipe_degradation({"ir_dir": str(tmp_path), "gates": {"reverb": 1.5}})


def test_full_chain_runs_on_real_files(tmp_path):
    ir_dir = _write_ir_dir(tmp_path / "irs")
    room_tone_dir = _write_ir_dir(tmp_path / "roomtone")
    recipe = degradation.get_final_recipe_degradation(
        {
            "ir_dir": str(ir_dir),
            "room_tone_dir": str(room_tone_dir),
            "gates": {"clean": 0.0, "reverb": 1.0, "room_tone": 1.0, "far_speaker": 1.0, "clipping": 1.0},
        }
    )
    audio = np.sin(np.linspace(0, 2000, 3 * 16_000)).astype(np.float32) * 0.5

    output = recipe(audio, sample_rate=16_000)

    assert output.dtype == np.float32
    assert output.shape == audio.shape
    assert np.isfinite(output).all()
    assert not np.allclose(output, audio)


def test_rejects_non_16khz_audio(tmp_path):
    recipe = degradation.get_final_recipe_degradation({"ir_dir": str(_write_ir_dir(tmp_path / "irs"))})
    with pytest.raises(ValueError, match="16 kHz"):
        recipe(np.zeros(100, dtype=np.float32), sample_rate=8_000)


def test_turn_level_gain_only_attenuates():
    audio = np.ones(10 * 16_000, dtype=np.float32)
    output = degradation.turn_level_gain(audio, np.random.default_rng(1), drop_db=12.0, far_fraction=0.5)

    far_gain = 10 ** (-12 / 20)
    assert np.all(np.isclose(output, 1.0) | np.isclose(output, far_gain))
    assert output.min() < 1.0
