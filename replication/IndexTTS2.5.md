# IndexTTS-2.5 评测结果

**模型**: [indextts2.5](../registry/model/indextts.yaml)
**模型仓库**: [IndexTeam/IndexTTS-2.5](https://huggingface.co/IndexTeam/IndexTTS-2.5)
**评测日期**: 2026/12/03
**结果记录**: [#2040220 IndexTTS-2.5 评测结果记录](https://modelbest.feishu.cn/wiki/PV3CwkUz4iicD4kcraRcwEoXnyW)

**指标说明**:
- **WER/CER⬇️**: 词/字错误率，越低越好
- **SIM/SIMO⬆️**: 说话人相似度，越高越好

本次记录只包含复现结果；未在对应技术报告中找到同口径官方数值的项不标注官方对照。

## Seed-TTS-Eval

| 数据集 | 语言 | WER/CER/%⬇️ |
|---|---|---:|
| `seed_tts_eval_zh` | 中文 | 1.66 |
| `seed_tts_eval_en` | 英文 | 2.45 |

判官：中文使用 Paraformer，英文使用 seed-tts-whisper。

## MiniMax-MLS-Test

| 数据集 | 语言 | WER/CER/%⬇️ | SIM/%⬆️ |
|---|---|---:|---:|
| `minimax_tts_chinese` | 中文 | 0.56 | 78.66 |
| `minimax_tts_english` | 英文 | 2.74 | 71.37 |
| `minimax_tts_arabic` | 阿拉伯语 | 6.13 | 77.33 |
| `minimax_tts_spanish` | 西班牙语 | 3.37 | 73.42 |
| `minimax_tts_japanese` | 日语 | 4.92 | 79.20 |

判官：WER/CER 使用 `qwen3-asr-1.7b`，SIM 使用 `wavlm_large`。

## 评测配置

- **推理模式**: zero-shot voice cloning
- **推理参数**: `use_bf16=true`，`duration_factor=1.0`
- **语言**: 支持中文、英文、日语、西班牙语和阿拉伯语
- **语言标签**: 数据集语言名会归一化为 `zh/en/ja/es/ar`
- **warmup**: 首条请求使用其参考音频做一次短文本 warmup，避免首次 NVRTC 编译超时
- **原始任务状态**: 6/7 成功，1 失败；本表填入结果记录文档中已汇总的 7 个数据集指标，未追溯失败项的详细成因

## Evaluation Commands

Seed-TTS-Eval：

```bash
python audio_evals/main.py \
  --model indextts2.5 \
  --dataset seed_tts_eval_zh \
  --prompt voice-clone \
  --save res \
  --two_phase \
  --workers 1
```

```bash
python audio_evals/main.py \
  --model indextts2.5 \
  --dataset seed_tts_eval_en \
  --prompt voice-clone \
  --save res \
  --two_phase \
  --workers 1
```

MiniMax-MLS-Test：

```bash
python audio_evals/main.py \
  --model indextts2.5 \
  --dataset <minimax_tts_chinese|minimax_tts_english|minimax_tts_arabic|minimax_tts_spanish|minimax_tts_japanese> \
  --prompt voice-clone \
  --save res \
  --two_phase \
  --workers 1
```
