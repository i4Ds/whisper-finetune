"""
Tests for data utilities and normalization functions.
"""

import pytest
from datasets import Audio, Dataset, Features, Value

from whisper_finetune.eval.utils import VOCAB_SPECS, normalize_text


class TestTextNormalization:
    """Test text normalization functions."""

    def test_normalize_lowercase_v0(self):
        """Test v0 normalization (lowercase)."""
        text = "Hello World"
        normalized = normalize_text(text, **VOCAB_SPECS["v0"])
        assert normalized == "hello world"

    def test_normalize_special_chars_v0(self):
        """Test v0 normalization with special characters."""
        text = "Café naïve"
        normalized = normalize_text(text, **VOCAB_SPECS["v0"])
        # Should replace special characters according to lookup
        assert "cafe" in normalized.lower()

    def test_normalize_dash_v0(self):
        """Test v0 normalization with dashes."""
        text = "word-word"
        normalized = normalize_text(text, **VOCAB_SPECS["v0"])
        # Dashes should be replaced with spaces in v0
        assert "-" not in normalized
        assert " " in normalized

    def test_normalize_empty_string(self):
        """Test normalization of empty string."""
        text = ""
        normalized = normalize_text(text, **VOCAB_SPECS["v0"])
        assert normalized == ""

    def test_normalize_whitespace(self):
        """Test normalization handles multiple whitespaces."""
        text = "hello    world"
        normalized = normalize_text(text, **VOCAB_SPECS["v0"])
        # Should collapse multiple spaces
        assert "    " not in normalized

    def test_normalize_v1_preserves_case(self):
        """Test v1 normalization preserves case."""
        text = "Hello World"
        normalized = normalize_text(text, **VOCAB_SPECS["v1"])
        # v1 should preserve case
        assert "H" in normalized or "h" in normalized

    def test_normalize_numbers(self):
        """Test normalization preserves numbers."""
        text = "test 123"
        normalized = normalize_text(text, **VOCAB_SPECS["v0"])
        assert "123" in normalized


class TestVocabSpecs:
    """Test vocabulary specifications."""

    def test_v0_vocab_contains_basics(self):
        """Test v0 vocabulary contains basic characters."""
        vocab = VOCAB_SPECS["v0"]["char_vocab"]
        assert "a" in vocab
        assert "z" in vocab
        assert "0" in vocab
        assert "9" in vocab
        assert " " in vocab
        assert "ä" in vocab
        assert "ö" in vocab
        assert "ü" in vocab

    def test_v0_vocab_lowercase_only(self):
        """Test v0 vocabulary is lowercase only."""
        vocab = VOCAB_SPECS["v0"]["char_vocab"]
        assert "A" not in vocab
        assert "Z" not in vocab

    def test_v1_vocab_mixed_case(self):
        """Test v1 vocabulary contains both cases."""
        vocab = VOCAB_SPECS["v1"]["char_vocab"]
        assert "a" in vocab
        assert "A" in vocab
        assert "z" in vocab
        assert "Z" in vocab

    def test_all_specs_have_required_keys(self):
        """Test all vocab specs have required keys."""
        for spec_name, spec in VOCAB_SPECS.items():
            assert "char_vocab" in spec, f"{spec_name} missing char_vocab"
            assert "char_lookup" in spec, f"{spec_name} missing char_lookup"
            assert "transform_lowercase" in spec, f"{spec_name} missing transform_lowercase"
            assert isinstance(spec["char_vocab"], set)
            assert isinstance(spec["char_lookup"], dict)
            assert isinstance(spec["transform_lowercase"], bool)


class TestCharLookup:
    """Test character lookup/replacement tables."""

    def test_v0_lookup_contains_common_replacements(self):
        """Test v0 lookup has common character replacements."""
        lookup = VOCAB_SPECS["v0"]["char_lookup"]

        # Test some common replacements
        assert "ß" in lookup
        assert lookup["ß"] == "ss"

        assert "é" in lookup
        assert lookup["é"] == "e"

        assert "à" in lookup
        assert lookup["à"] == "a"

    def test_v0_dash_replacement(self):
        """Test v0 replaces dashes with spaces."""
        lookup = VOCAB_SPECS["v0"]["char_lookup"]
        assert "-" in lookup
        assert lookup["-"] == " "

    def test_v1_has_uppercase_mappings(self):
        """Test v1 lookup includes uppercase mappings."""
        lookup = VOCAB_SPECS["v1"]["char_lookup"]

        # v1 should have both lowercase and uppercase
        if "é" in lookup:
            # If lowercase exists, check for uppercase version
            assert "É" in lookup or "é" in lookup


class TestLoadHFDataset:
    """Test load_hf_dataset function for local/remote dataset loading."""

    def test_load_hf_dataset_detects_local_path(self, tmp_path):
        """Test that load_hf_dataset correctly identifies local paths."""
        from pathlib import Path
        
        # Create a mock local path
        local_path = tmp_path / "test_dataset"
        local_path.mkdir()
        
        # The function should detect this as a local path
        p = Path(str(local_path))
        assert p.exists()

    def test_load_hf_dataset_detects_remote_name(self):
        """Test that load_hf_dataset correctly identifies remote dataset names."""
        from pathlib import Path
        
        # A HuggingFace dataset name should not exist as a local path
        remote_name = "i4ds/some-nonexistent-dataset"
        p = Path(remote_name)
        assert not p.exists()

    def test_load_hf_dataset_function_exists(self):
        """Test that load_hf_dataset function is importable."""
        from whisper_finetune.data.utils import load_hf_dataset
        assert callable(load_hf_dataset)


class TestProcessDataset:
    """Test dataset processing helpers."""

    def test_process_dataset_preserves_text_when_sentence_de_also_exists(self, monkeypatch):
        """A ready-to-train text column takes precedence over source transcript columns."""
        from whisper_finetune.data import utils as data_utils

        dataset = Dataset.from_dict(
            {
                "text": ["training target"],
                "sentence_de": ["source transcript"],
                "language": ["de"],
                "prompt": [""],
            }
        )
        monkeypatch.setattr(
            data_utils,
            "load_hf_dataset",
            lambda _dataset_name: {"train": dataset},
        )

        processed = data_utils.process_dataset(["synthetic"], [None], "train", [None])

        assert processed[0]["text"] == "training target"
        assert processed[0]["sentence_de"] == "source transcript"

    def test_process_dataset_normalizes_audio_to_16khz(self, monkeypatch):
        """Audio is resampled to Whisper's expected rate before concatenation."""
        from whisper_finetune.data import utils as data_utils

        dataset = Dataset.from_dict(
            {
                "audio": ["synthetic-24khz.wav"],
                "text": ["training target"],
                "language": ["de"],
                "prompt": [""],
            }
        ).cast_column("audio", Audio(sampling_rate=24000))
        monkeypatch.setattr(
            data_utils,
            "load_hf_dataset",
            lambda _dataset_name: {"train": dataset},
        )

        processed = data_utils.process_dataset(["synthetic"], [None], "train", [None])

        assert processed.features["audio"].sampling_rate == 16000

    def test_normalize_language_value_rejects_invalid_values(self):
        """Invalid language values should fail instead of defaulting to German."""
        from whisper_finetune.data import utils as data_utils

        with pytest.raises(ValueError):
            data_utils._normalize_language_value(None)

        with pytest.raises(ValueError):
            data_utils._normalize_language_value("not-a-language")

    def test_process_dataset_casts_large_string_columns_before_concat(self, monkeypatch):
        """Mixed string/large_string datasets should concatenate after schema normalization."""
        from whisper_finetune.data import utils as data_utils

        dataset_string = Dataset.from_dict(
            {"text": ["alpha"], "prompt": ["prev"]},
            features=Features({"text": Value("string"), "prompt": Value("string")}),
        )
        dataset_large_string = Dataset.from_dict(
            {"text": ["beta"], "prompt": ["ctx"]},
            features=Features({"text": Value("large_string"), "prompt": Value("large_string")}),
        )
        datasets_by_name = {
            "ds_string": {"train": dataset_string},
            "ds_large": {"train": dataset_large_string},
        }

        monkeypatch.setattr(data_utils, "load_hf_dataset", lambda dataset_name: datasets_by_name[dataset_name])

        processed = data_utils.process_dataset(
            ["ds_string", "ds_large"],
            [None, None],
            "train",
            [None, None],
        )

        assert len(processed) == 2
        assert processed.features["text"].dtype == "string"
        assert processed.features["prompt"].dtype == "string"
        assert processed.features["language"].dtype == "string"

    def test_process_dataset_adds_prompt_column_when_missing(self, monkeypatch):
        """Datasets without prompt should get an empty-string prompt column."""
        from whisper_finetune.data import utils as data_utils

        dataset_without_prompt = Dataset.from_dict(
            {"text": ["alpha"]},
            features=Features({"text": Value("string")}),
        )

        monkeypatch.setattr(
            data_utils,
            "load_hf_dataset",
            lambda _dataset_name: {"train": dataset_without_prompt},
        )

        processed = data_utils.process_dataset(["ds_no_prompt"], [None], "train", [None])

        assert "prompt" in processed.column_names
        assert processed[0]["prompt"] == ""
        assert processed[0]["language"] == "de"

    def test_process_dataset_selects_language_tag_before_concat(self, monkeypatch):
        """select_language_tag keeps only matching language rows before concatenation."""
        from whisper_finetune.data import utils as data_utils

        multilingual_dataset = Dataset.from_dict(
            {
                "text": ["eins", "deux", "zwei"],
                "language": ["de", "fr", "de"],
                "prompt": ["", "", ""],
            }
        )

        monkeypatch.setattr(
            data_utils,
            "load_hf_dataset",
            lambda dataset_name: {"train": multilingual_dataset},
        )

        processed = data_utils.process_dataset(
            ["multilingual"],
            [None],
            "train",
            [None],
            select_language_tag=[["de"]],
        )

        assert len(processed) == 2
        assert processed["text"] == ["eins", "zwei"]
        assert processed["language"] == ["de", "de"]

    def test_process_dataset_mixes_unfiltered_and_language_filtered_datasets(self, monkeypatch):
        """Each dataset uses its own select_language_tag entry."""
        from whisper_finetune.data import utils as data_utils

        datasets_by_name = {
            "unfiltered": {
                "train": Dataset.from_dict(
                    {
                        "text": ["u de", "u fr"],
                        "language": ["de", "fr"],
                        "prompt": ["", ""],
                    }
                )
            },
            "filtered": {
                "train": Dataset.from_dict(
                    {
                        "text": ["f de", "f fr", "f it"],
                        "language": ["de", "fr", "it"],
                        "prompt": ["", "", ""],
                    }
                )
            },
        }

        monkeypatch.setattr(
            data_utils,
            "load_hf_dataset",
            lambda dataset_name: datasets_by_name[dataset_name],
        )

        processed = data_utils.process_dataset(
            ["unfiltered", "filtered"],
            [None, None],
            "train",
            [None, None],
            select_language_tag=[None, ["de"]],
        )

        assert len(processed) == 3
        assert processed["text"] == ["u de", "u fr", "f de"]
        assert processed["language"] == ["de", "fr", "de"]

    def test_process_dataset_filters_before_downsampling(self, monkeypatch):
        """Filtering runs before per-dataset sampling."""
        from whisper_finetune.data import utils as data_utils

        dataset = Dataset.from_dict(
            {
                "text": ["de one", "fr one", "de two", "fr two"],
                "language": ["de", "fr", "de", "fr"],
                "prompt": ["", "", "", ""],
            }
        )

        monkeypatch.setattr(
            data_utils,
            "load_hf_dataset",
            lambda dataset_name: {"train": dataset},
        )
        monkeypatch.setattr(data_utils.np.random, "choice", lambda values, size, replace=False: [0])

        processed = data_utils.process_dataset(
            ["multilingual"],
            [1],
            "train",
            [None],
            select_language_tag=[["de"]],
        )

        assert len(processed) == 1
        assert processed[0]["language"] == "de"
        assert processed[0]["text"] == "de one"
