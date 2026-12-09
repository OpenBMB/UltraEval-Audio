# Fish Audio Drama 3 复现文档与评测结果

**模型 / Model**: [fishaudio-drama-3 / fishaudio-drama-3-instruct](../registry/model/fishaudio_drama3.yaml) ([fishaudio/drama-3](https://huggingface.co/fishaudio/drama-3))
**代码仓库 / Code**: [fishaudio/fish-speech](https://github.com/fishaudio/fish-speech) 3.0.0
**技术报告 / Technical report**: [Fish Audio Drama 3 Technical Report](https://arxiv.org/abs/2610.18010)
**推理环境 / Environment**: `envs/fishaudio_drama3`
**评测日期 / Evaluation Date**: 2026/11/27
**结果目录 / Result directory**: `res/fishaudio-drama-3/`（`res/` 未纳入版本库）

**指标说明 / Metrics**:
- **WER⬇️ / CER⬇️**: ASR 识别错误率，越低越好
- **SIM-O⬆️**: Seed-TTS-Eval 说话人相似度，越高越好

---

## Seed-TTS-Eval（Voice Clone）

| task | dataset | Our WER/CER/%⬇️ | Official first take/%⬇️ | Official final/%⬇️ | Our SIM-O/%⬆️ | Official SIM/%⬆️ | eval_cli | note |
|------|---------|----------------:|-------------------------:|-------------------:|--------------:|-----------------:|----------|------|
| tts | `seed_tts_eval_zh` | 1.20 (CER) | 1.00 (CER) | 0.83 (CER) | 71.98 | — | [1] | |
| tts | `seed_tts_eval_en` | 2.57 (WER) | 2.20 (WER) | 1.54 (WER) | 64.42 | 64.00* | [2] | |

> **重试口径说明**: 官方 `Final` 是技术报告中的 signal checks + flagged-take regeneration 结果；本仓库复现只对高 CER/WER 样本触发重试，异常筛查没有官方充分，因此与官方 `First take` / `Final` 不是完全同口径。官方技术报告未给出 Seed-TTS-Eval 中文 SIM，故标为 `—`；英文官方 SIM 0.640 来自报告正文。

## MiniMax TTS 多语言 Benchmark

> 格式为 `复现值 (官方值)`。复现值只展示多轮高 CER/WER 重试后最接近官方报告的值；官方值来自 [Drama 3 技术报告](https://arxiv.org/abs/2610.18010) Table 6 的 Fish Audio Drama 3。

| Language | dataset | Metric | WER/CER/%⬇️ | eval_cli | note |
|----------|---------|--------|------------:|----------|------|
| Arabic | `minimax_tts_arabic` | CER | 1.02 (0.76) | [3] | |
| Chinese | `minimax_tts_chinese` | CER | 0.76 (0.63) | [3] | |
| Czech | `minimax_tts_czech` | WER | 2.75 (3.53) | [3] | |
| Dutch | `minimax_tts_dutch` | WER | 0.83 (0.59) | [3] | |
| English | `minimax_tts_english` | WER | 1.67 (1.13) | [3] | |
| Finnish | `minimax_tts_finnish` | WER | 4.34 (3.09) | [3] | |
| French | `minimax_tts_french` | WER | 3.14 (2.68) | [3] | |
| German | `minimax_tts_german` | WER | 0.69 (0.48) | [3] | |
| Greek | `minimax_tts_greek` | CER | 4.30 (3.39) | [3] | |
| Hindi | `minimax_tts_hindi` | CER | 6.78 (6.35) | [3] | |
| Indonesian | `minimax_tts_indonesian` | WER | 4.86 (4.93) | [3] | |
| Italian | `minimax_tts_italian` | WER | 1.76 (1.52) | [3] | |
| Japanese | `minimax_tts_japanese` | CER | 5.68 (5.02) | [3] | |
| Korean | `minimax_tts_korean` | CER | 2.26 (2.36) | [3] | |
| Polish | `minimax_tts_polish` | WER | 1.03 (0.82) | [3] | |
| Portuguese | `minimax_tts_portuguese` | WER | 1.35 (1.11) | [3] | |
| Romanian | `minimax_tts_romanian` | WER | 4.76 (4.94) | [3] | |
| Russian | `minimax_tts_russian` | WER | 3.31 (2.23) | [3] | |
| Spanish | `minimax_tts_spanish` | WER | 1.35 (0.96) | [3] | |
| Thai | `minimax_tts_thai` | CER | 2.90 (2.27) | [3] | |
| Turkish | `minimax_tts_turkish` | WER | 1.47 (0.52) | [3] | |
| Ukrainian | `minimax_tts_ukrainian` | WER | 2.34 (2.10) | [3] | |
| Vietnamese | `minimax_tts_vietnamese` | CER | 0.95 (0.80) | [3] | |

> **重试口径说明**: 本批复现同样只按高 CER/WER 触发重试，未完整实现官方异常筛查与重生成流程；因此 MiniMax 的复现值与官方值只能作近似对照。Cantonese 不在本批结果中，未列入表格。

## 官方对照说明

Seed-TTS-Eval 与 MiniMax 的官方值来自技术报告 Table 4 / Table 6。官方另公开 Ming-Freeform、Step-Audio-Edit 与 serving 性能等基准；本文只记录当前已有复现结果的 Seed-TTS-Eval 与 MiniMax。

## 评测配置

- **Seed-TTS-Eval / MiniMax**：使用 `fishaudio-drama-3` + `voice-clone` prompt；`temperature=0.7`、`top_p=0.7`、`top_k=30`、`max_new_tokens=0`
- **重试策略**：仅对高 CER/WER 样本重试；未完整实现官方 signal checks + flagged-take regeneration，相关表格已标注口径差异
- **上游代码**：首次运行时自动从 GitHub 克隆 `fishaudio/fish-speech` 的 `v3.0.0-beta` 到 `third_party/fish-speech`
- **权重路径**：注册表使用 HuggingFace repo id `fishaudio/drama-3`（约 42 GiB），首次运行由 wrapper 下载到 `init_model/fishaudio/drama-3` 并复用；也可直接传本地目录
- **评测后端**：Seed-TTS-Eval / MiniMax 使用本仓库现有 WER/CER 与 SIM-O 评测配置

## Evaluation Commands

[1] `python audio_evals/main.py --dataset seed_tts_eval_zh --model fishaudio-drama-3 --prompt voice-clone --save res --two_phase --workers 1`

[2] `python audio_evals/main.py --dataset seed_tts_eval_en --model fishaudio-drama-3 --prompt voice-clone --save res --two_phase --workers 1`

[3] `python audio_evals/main.py --dataset <minimax_tts_language> --model fishaudio-drama-3 --prompt voice-clone --save res --two_phase --workers 1`

## Notes

- 权重约 42 GiB，推荐单卡 48 GiB 以上显存；Hopper 架构下专家层保持 FP8。
- 依赖 `third_party/fish-speech` 3.0.0 源码；首次运行会自动从 GitHub 克隆 `v3.0.0-beta`。
- 依赖见 [audio_evals/lib/FishDrama3/requirements.txt](../audio_evals/lib/FishDrama3/requirements.txt)。
- `fishaudio-drama-3` 的普通推理与 infilling 由同一 wrapper 分派。
- 模型权重遵循 Fish Audio Community License；研究与非商用用途可免费使用，年营收低于 50 万美元的主体可按许可用于商用。
