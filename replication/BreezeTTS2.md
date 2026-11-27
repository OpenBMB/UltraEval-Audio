# Breeze TTS 2 复现文档与评测结果

**模型 / Model**: [breeze-tts-2 / breeze-tts-2-instruct](../registry/model/breeze_tts.yaml) ([BreezeBlue/Breeze-TTS-2](https://huggingface.co/BreezeBlue/Breeze-TTS-2))
**代码仓库 / Code**: [breezeblue-ai/breeze-tts](https://github.com/breezeblue-ai/breeze-tts)
**推理环境 / Environment**: `envs/breeze_tts`
**评测日期 / Evaluation Date**: 2026/11/26
**结果目录 / Result directory**: `res/breeze-tts-2/`、`res/breeze-tts-2-instruct/`（`res/` 未纳入版本库）

**指标说明 / Metrics**:
- **WER⬇️ / CER⬇️**: ASR 识别错误率，越低越好
- **speaker_sim⬆️**: CV3-Eval 说话人相似度，越高越好
- **APS⬆️ / DSD⬆️ / RP⬆️**: InstructTTSEval 三类指令遵循准确率，越高越好
- **AVG⬆️**: APS、DSD、RP 的算术平均值

---

## CV3-Eval（Zero-Shot Voice Clone）

| task | dataset | WER/CER/%⬇️ | speaker_sim/%⬆️ | eval_cli | note |
|------|---------|------------:|-----------------:|----------|------|
| tts | `cv3_zero_shot_zh` | 4.15 (CER) | 71.57 | [1] | |
| tts | `cv3_zero_shot_en` | 4.62 (WER) | 64.97 | [2] | |
| tts | `cv3_zero_shot_hard_zh` | 8.59 (CER) | 66.60 | [3] | |
| tts | `cv3_zero_shot_hard_en` | 7.22 (WER) | 64.57 | [4] | |

## InstructTTSEval（Voice Design）

| dataset | APS/%⬆️ | DSD/%⬆️ | RP/%⬆️ | AVG/%⬆️ | eval_cli | note |
|---------|--------:|--------:|------:|--------:|----------|------|
| `instruct-tts-eval-zh` | 90.60 | 84.50 | 68.50 | **81.20** | [5] | |
| `instruct-tts-eval-en` | 91.70 | 90.50 | 78.60 | **86.93** | [6] | |
| overall | 91.15 | 87.50 | 73.55 | **84.07** | — | 中英文等权汇总 |

## 官方对照说明

Breeze TTS 2 官方 README、Hugging Face model card 与官方 blog **未公布 CV3-Eval 或 InstructTTSEval 的结果**。因此上表为 UltraEval-Audio `main` 评测口径下的复现值，目前没有官方数值可对齐。

官方公开的是其自有 Voice Design、Voice Direction 与 Latency benchmark；这些指标与本文的 WER/CER、speaker_sim、APS/DSD/RP 不属于同一评测口径，不能直接比较。

## 评测配置

- **CV3-Eval**：使用 `breeze-tts-2` + `voice-clone` prompt；`seed=42`、`cfg_scale=1.0`、`fast_all=false`
- **InstructTTSEval**：使用 `breeze-tts-2-instruct` + `instruct-tts` prompt；`seed=42`、`cfg_scale=4.0`、`fast_all=false`
- **上游代码**：wrapper 固定 checkout 到 `breezeblue-ai/breeze-tts` 的 `6eba901`
- **评测后端**：CV3 使用本仓库 CV3 官方评测配置与 `speaker_sim` evaluator；InstructTTSEval 使用 `gemini-2.5-pro` judge

## Evaluation Commands

[1] `python audio_evals/main.py --dataset cv3_zero_shot_zh --model breeze-tts-2 --prompt voice-clone --save res --two_phase --workers 1`

[2] `python audio_evals/main.py --dataset cv3_zero_shot_en --model breeze-tts-2 --prompt voice-clone --save res --two_phase --workers 1`

[3] `python audio_evals/main.py --dataset cv3_zero_shot_hard_zh --model breeze-tts-2 --prompt voice-clone --save res --two_phase --workers 1`

[4] `python audio_evals/main.py --dataset cv3_zero_shot_hard_en --model breeze-tts-2 --prompt voice-clone --save res --two_phase --workers 1`

[5] `export GOOGLE_API_KEY="<your-gemini-api-key>" && python audio_evals/main.py --dataset instruct-tts-eval-zh --model breeze-tts-2-instruct --prompt instruct-tts --save res --two_phase --workers 1`

[6] `export GOOGLE_API_KEY="<your-gemini-api-key>" && python audio_evals/main.py --dataset instruct-tts-eval-en --model breeze-tts-2-instruct --prompt instruct-tts --save res --two_phase --workers 1`

## Notes

- 权重约 7.7 GiB，建议使用 12 GiB 以上显存；模型权重为研究/非商用许可。
- 首次运行时，wrapper 会在 `third_party/breeze-tts` 克隆上游代码并 checkout 到 `6eba901`。
- 依赖见 [audio_evals/lib/BreezeTTS/requirements.txt](../audio_evals/lib/BreezeTTS/requirements.txt)。
