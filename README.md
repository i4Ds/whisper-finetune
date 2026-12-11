# Whisper-Finetune

[![MIT License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![GitHub issues](https://img.shields.io/github/issues/i4ds/whisper-finetune.svg)](https://github.com/i4ds/whisper-finetune/issues)

This repository contains code for fine-tuning Whisper speech-to-text models. It supports:

- Multi-dataset validation with macro averages
- WER, CER, NLL, log-probability, entropy, and calibration metrics
- Single-GPU and PyTorch DDP training
- LoRA training and LoRA checkpoint merging
- Timestamp training
- Prompt training
- Stochastic depth, SpecAugment, gradient checkpointing, and mixed precision
- Waveform augmentation, including on-the-fly degradation with measured room impulse responses
- W&B logging and local checkpointing

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/i4ds/whisper-finetune.git
   cd whisper-finetune
   ```

2. Create and activate a virtual environment (strongly recommended) with Python 3.11 or higher.

3. Install the package in editable mode:
   ```bash
   pip install -e .
   ```
   
   Or using UV (very strongly recommended):
   ```bash
   uv pip install -e .
   ```

4. (Optional) Download the room impulse responses used by the audio degradation
   augmentation (see [Audio degradation](#audio-degradation)):
   ```bash
   python scripts/download_mit_irs.py
   ```

## Data
Please have a look at https://github.com/i4Ds/whisper-prep. The data is passed as a [🤗 Datasets](https://huggingface.co/docs/datasets/en/index) to the script.

### Timestamp handling

Training records may include Whisper timestamp tokens in the transcript, for example:

```text
<|0.00|> Some text.<|3.64|><|3.66|> More text.<|7.78|>
```

The data loader behaves differently depending on whether no-timestamp training is enabled:

- With `no_timestamps=True`, timestamp tokens are removed from the decoder labels and the `<|notimestamps|>` special token is added.
- With `no_timestamps=False`, timestamp tokens are kept in the decoder labels and the model is trained to predict them.

The two config keys interact, and the boolean wins:

```python
no_timestamps = self.no_timestamp_training or torch.rand(1).item() < self.no_timestamps_rate
```

With `no_timestamp_training: True`, **every** sample is trained with `<|notimestamps|>` and
`no_timestamp_rate` has no effect. To train on a mixture, set `no_timestamp_training: False`
and use `no_timestamp_rate` alone — `0.5` means half the samples get `<|notimestamps|>`.

This matters for deployment. A model trained only without timestamps cannot predict them, and
Whisper's long-form decoding advances its 30 second window using exactly those predictions. Such
a model can score well on short clips and then emit full-width 30 second segments on long audio,
making the segment timings unusable for subtitles or for anything that consumes segment
boundaries. The transcript text itself can stay largely intact, which is what makes this easy to
miss: WER does not move, and no text is obviously absent - only the timings are wrong. Several configs under `configs/` set `no_timestamp_training: True`
together with `no_timestamp_rate: 0.5`; that combination trains with no timestamps at all.

This mirrors the upstream behaviour in
[jumon/whisper-finetuning](https://github.com/jumon/whisper-finetuning), which this repository
started from. There the same short-circuit exists, but it is spelled out in the CLI help for
`--no-timestamps-rate`: *"How often to use the no-timestamps mode. Only used if
`--no-timestamps-training` is NOT set."* The note is worth keeping now that the two settings
live together in YAML, where both are easy to set at once.

Audio is normally padded or trimmed to Whisper's 30 second window. There is one special case in no-timestamp training: if the transcript ends with two consecutive timestamp tokens, such as:

```text
... final text.<|24.28|><|24.94|>
```

the loader treats the last timestamp as the start of a following partial segment. In that case, with `no_timestamps=True`, the mel spectrogram is cut at `24.94` seconds and then padded back to the 30 second training window so the remaining time is represented as silence.

If the transcript ends with only one timestamp token, such as:

```text
... final text.<|25.58|>
```

this special cut is not applied. With `no_timestamps=True`, the timestamp is still removed from the labels, but the audio follows the normal 30 second padding/trimming path.

## Augmentation

All augmentation is configured under `augmentation:` in the training config and applies to the
training set only. Validation data is never augmented.

| Config key | What it does |
| --- | --- |
| `spec_augment` | Time/frequency masking and time warping on the log-mel spectrogram |
| `deep_spec_augment` | SpecAugment-style masking inside the encoder layers |
| `extremes_spec_augment` | Masks the lowest/highest mel bins |
| `bpe_dropout` | BPE dropout on the target tokens |
| `audio_augment.apply_baseline_aug` | Time stretch (`audio_augment.time_stretch.min_rate` / `max_rate`) |
| `audio_augment.apply_office_aug` | Simulated office room, MP3 compression and bit crushing |
| `audio_augment.apply_advanced_aug` | Background noise, filters, gain and pitch changes |
| `audio_augment.final_recipe` | Degradation with measured room impulse responses, see below |
| `audio_augment.skip_for` | List of dataset names for which waveform augmentation is skipped |

`configs/example_config.yaml` documents every key.

### Audio degradation

Clean corpora (studio recordings, podcasts, read speech) sound very different from real-world
recordings. The degradation recipe in `src/whisper_finetune/model/degradation.py` makes clean
training audio sound like it was captured in an ordinary room, on the fly and with fresh randomness
for every sample. Each stage is gated by its own probability and runs in this order:

1. **Reverb** with a randomly chosen *measured* room impulse response (IR).
2. **Room tone** (optional): background noise from your own recordings, mixed in at 5-15 dB SNR.
3. **Far speaker**: random 3-8 s turns are attenuated by 12 dB, like a speaker away from the microphone.
4. **Clipping** distortion.

A `clean` fraction of the samples skips all stages, so the model still sees unaltered audio.

**1. Download the impulse responses.** The recipe uses the
[MIT Acoustical Reverberation Scene Statistics Survey](https://mcdermottlab.mit.edu/Reverb/IR_Survey.html)
(Traer & McDermott, 2016), 270 IRs measured in everyday spaces. The script downloads the survey,
resamples it to 16 kHz, estimates each room's reverberation time (T60) and keeps the mid-sized rooms
(T60 between 0.45 and 0.9 s, 52 IRs):

```bash
python scripts/download_mit_irs.py                      # -> assets/audio_degradation/irs_mid
python scripts/download_mit_irs.py --out my_irs --t60-min 0.3 --t60-max 1.2
```

Any other directory of 16 kHz `.wav` impulse responses works as well. Please cite the survey if
you publish results trained with it. `assets/` is git-ignored.

**2. Enable it in the training config:**

```yaml
augmentation:
  audio_augment:
    apply_office_aug: False
    apply_baseline_aug: False
    apply_advanced_aug: False
    skip_for: []                    # e.g. [my_noisy_corpus]: dataset names to leave untouched

    final_recipe:
      apply: True
      ir_dir: assets/audio_degradation/irs_mid
      room_tone_dir: null           # optional: directory of .wav background recordings
      min_snr_db: 5.0               # room-tone SNR range
      max_snr_db: 15.0
      far_speaker_drop_db: 12.0     # attenuation of "far" turns
      far_turn_fraction: 0.4        # share of turns that are "far"
      min_turn_seconds: 3.0
      max_turn_seconds: 8.0
      gates:                        # probability of each stage
        clean: 0.25                 # skip every stage
        reverb: 0.8
        room_tone: 0.8
        far_speaker: 0.3
        clipping: 0.25
```

All keys except `apply` are optional and default to the values above. Without `room_tone_dir`, the
room-tone stage is disabled and a message is printed at start-up. Room tone works best when it is
recorded in the setting you want to transcribe; nothing of that kind ships with this repository.
For compatibility, `assets_dir: <dir>` is also accepted. It reads IRs from `<dir>/irs_mid` and,
if present, room tone from `<dir>/roomtone`.

The recipe can be combined with the other `audio_augment` options. They run in the order baseline,
office, advanced, degradation.

**Skipping datasets.** When several training datasets are mixed, `skip_for` turns off all waveform
augmentation for datasets that already contain real-world audio. An entry matches when it is a
case-insensitive substring of the dataset name in `train_datasets`, so `skip_for: [call_center]`
skips `/data/call_center_v2/train/hf`. Spectrogram augmentation (SpecAugment) still applies.

## Usage

1. Create a configuration file (see `configs/example_config.yaml` for a fully documented example)

2. Run the fine-tuning script:
   ```bash
   python src/whisper_finetune/scripts/finetune.py --config configs/example_config.yaml
   ```

   On SLURM, use the provided batch script:
   ```bash
   sbatch sc_sbatch.sh configs/example_config.yaml
   ```

   For DDP, request multiple GPUs. `sc_sbatch.sh` detects the allocated GPUs through `CUDA_VISIBLE_DEVICES` and launches `torchrun` with one process per GPU:
   ```bash
   sbatch --gres=gpu:4 --cpus-per-task=32 sc_sbatch.sh configs/config_large_v3_best_muon_ddp4.yaml
   ```

   DDP uses `DistributedSampler`, rank-0-only logging/evaluation/checkpointing, and `model.no_sync()` during gradient accumulation. `training.accum_grad_steps` is the global accumulation window and must be divisible by `WORLD_SIZE`; with `accum_grad_steps: 8` and 4 GPUs each rank uses 2 local accumulation steps. The effective batch is:
   ```text
   batch_size * configured_accum_grad_steps
   ```
   so it stays comparable between single-GPU and DDP runs.

3. (Optional) Merge LoRA weights into a standard Whisper checkpoint (saved via `save_model`):
   ```bash
   python src/whisper_finetune/scripts/merge_lora_weights.py \
       --input /path/to/best_model.pt \
       --config configs/config_lora_only.yaml \
       --output /path/to/last_model_merged.pt
   ```

## Testing

Run the test suite:

```bash
pip install -e ".[dev]"
pytest
```

See [`tests/README.md`](tests/README.md) for more details.

## Deployment
We suggest using [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Useful scripts in `src/whisper_finetune/scripts/`:

- `convert_openai_to_hf.py`: convert a Whisper checkpoint in OpenAI format to the Hugging Face Transformers format.
- `upload_model_to_hub.py`: upload a checkpoint (local `.pt` or from a W&B run) to the Hugging Face Hub, optionally together with its faster-whisper (CTranslate2) version.
- `wandb_to_ct2_upload.py`: batch version that downloads checkpoints from W&B runs, converts them to CTranslate2 and uploads them.

Further quality improvements may be possible by serving requests with [whisperx](https://github.com/m-bain/whisperX).

## Configuration

Training is configured with YAML files. `configs/example_config.yaml` is a fully documented example;
the other files in `configs/` are the setups we use. See [Augmentation](#augmentation) for the
augmentation options.

## Thank you

The starting point of this repository was the excellent repository by [Jumon](https://github.com/jumon) at https://github.com/jumon/whisper-finetuning

## Contributing

We welcome contributions! Please feel free to submit a Pull Request.

## Support

If you encounter any problems, please file an issue along with a detailed description.

## Maintainer

- Vincenzo Timmel (vincenzo.timmel@fhnw.ch)

## Developers

- Vincenzo Timmel (vincenzo.timmel@fhnw.ch)
- Claudio Paonessa (info@noxenum.io)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
