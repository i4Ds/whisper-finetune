import importlib.util
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_mit_irs.py"
spec = importlib.util.spec_from_file_location("download_mit_irs", SCRIPT)
download_mit_irs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download_mit_irs)

SR = download_mit_irs.SAMPLE_RATE


def _exponential_ir(t60, seconds=2.0, delay=0.05, seed=0):
    """Noise with an exponential decay that drops 60 dB after ``t60`` seconds."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    tail = rng.standard_normal(len(t)) * 10 ** (-3 * t / t60)
    return np.concatenate([np.zeros(int(delay * SR)), [5.0], tail]).astype(np.float32)


def test_schroeder_t60_recovers_known_decay():
    for t60 in (0.3, 0.6, 1.0):
        assert abs(download_mit_irs.schroeder_t60(_exponential_ir(t60)[int(0.05 * SR) :]) - t60) < 0.1 * t60


def test_prepare_ir_trims_normalises_and_filters():
    ir, t60 = download_mit_irs.prepare_ir(_exponential_ir(0.6), 0.45, 0.9)

    assert 0.45 <= t60 < 0.9
    assert np.argmax(np.abs(ir)) == int(0.002 * SR)
    assert np.isclose(np.abs(ir).max(), 1.0)
    assert len(ir) <= int(SR * 1.5 * t60)
    assert download_mit_irs.prepare_ir(_exponential_ir(1.5), 0.45, 0.9) is None
    assert download_mit_irs.prepare_ir(np.zeros(10, dtype=np.float32), 0.45, 0.9) is None


def test_main_builds_ir_dir_from_local_zip(tmp_path):
    zip_path = tmp_path / "Audio.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        for name, t60 in (("h001_Kitchen.wav", 0.6), ("h002_Hall.wav", 1.6)):
            wav = tmp_path / name
            sf.write(wav, _exponential_ir(t60), SR)
            archive.write(wav, f"Audio/{name}")
        archive.writestr("__MACOSX/Audio/._h001_Kitchen.wav", b"junk")

    out = tmp_path / "irs_mid"
    assert download_mit_irs.main(["--zip", str(zip_path), "--out", str(out)]) == 0

    written = sorted(p.name for p in out.glob("*.wav"))
    assert len(written) == 1 and written[0].endswith("ms_h001_Kitchen.wav")
    data, sample_rate = sf.read(out / written[0])
    assert sample_rate == SR
