# Evaluate short English clips with the CUDA megakernel adapters

These optional `simple-asr` models return one transcript per **file**. They do
not stream partial results or measure serving latency. Use nonempty mono 16 kHz
WAV or FLAC files up to and including 30 seconds. There is no resampling,
truncation, language detection or fallback. Invalid files and decoder failures
are reported as errors, not empty transcripts. Check the failure count before
comparing WER.

| `--model` | Prepared checkout | Decoder |
| --- | --- | --- |
| `whisper-large-v3-megakernel` | [`WMK_ROOT`](https://github.com/infinityscroll/whisper-megakernel) | Whisper large-v3, FP16, English |
| `voxtral-mini-4b-realtime-2602-megakernel` | [`VOX_ROOT`](https://github.com/infinityscroll/voxtral-megakernel) | Voxtral Mini 4B Realtime 2602, BF16, fixed 480 ms delay |

## Prepare the worker

Follow the selected project's GPU build and model setup instructions first.
Use Linux, Python 3.12 in the checkout's `.venv`, and one visible supported
SM 120 GPU (the projects measured the RTX PRO 6000 Blackwell, not the
GeForce RTX 5090). Keep UltraEval's own environment separate. Set only the root you need, pointing to a **trusted**
checkout with `wmk.transcriber.Transcriber` or `vox.transcriber.Transcriber`:

```bash
export WMK_ROOT=/absolute/path/to/whisper-megakernel
# or: export VOX_ROOT=/absolute/path/to/voxtral-megakernel
```

The child process sources that checkout's `scripts/env.sh` and uses its
`.venv/bin/python`. If you store model files outside the checkout, export
`WMK_DATA` or `VOX_DATA` as an absolute path too. The worker loads one
transcriber on the first valid request and reuses it. It does not install
packages, build extensions or fetch weights.

## Score local files

From the UltraEval-Audio root, create `local_registry/dataset/short.yaml`:

```yaml
short-english:
  class: audio_evals.dataset.dataset.JsonlFile
  args:
    f_name: local_registry/clips.jsonl
    default_task: asr-3o
    ref_col: text
```

Put one recording per line in `local_registry/clips.jsonl`, for example:

```json
{"WavPath":"audio/hello.wav","text":"Hello there."}
```

Choose the matching model from the table. `simple-asr` supplies the audio
path and the `asr-3o` task scores plain text with English WER.

```bash
CUDA_VISIBLE_DEVICES=0 python -m audio_evals.main \
  --registry_path local_registry --dataset short-english --prompt simple-asr \
  --model whisper-large-v3-megakernel --workers 1 --use_model_pool off
```

Inspect `res/<model>/short-english/` for the per-recording JSONL and overall
scores. Record the checkout revision, build and GPU with any results.
