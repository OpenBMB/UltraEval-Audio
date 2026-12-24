# RVCBench 复现文档与评测结果

**数据集 / Dataset**: [Nanboy/RVCBench](https://huggingface.co/datasets/Nanboy/RVCBench)
**官方仓库 / Code**: [Nanboy-Ronan/RVCBench](https://github.com/Nanboy-Ronan/RVCBench)
**论文 / Paper**: [RVCBench: Benchmarking the Robustness of Voice Cloning Across Modern Audio Generation Models](https://arxiv.org/abs/2602.00443)
**实现 / Implementation**: [docs/rvcbench.md](../docs/rvcbench.md)
**评测环境 / Environment**: `envs/rvcbench`（`rvcbench==2.2.1`）
**评测日期 / Evaluation Date**: 2026/12/08
**结果目录 / Result directory**: `res/<model>/rvcbench_full_v1/`（`res/` 未纳入版本库）
**结果记录 / Result record**: [RVCBench总表](https://modelbest.feishu.cn/wiki/Pz6gwYjIiiziOXk0DjvcmQgan2g)

**指标说明 / Metrics**:
- **WER⬇️**: ASR 识别错误率，越低越好
- **SIM⬆️**: 说话人相似度（SpeechBrain ECAPA-TDNN），越高越好
- **SpeechMOS⬆️**: UTMOS22 strong 预测的自然度，约 1–5 分，越高越好
- **MCD⬇️**: Mel-Cepstral Distortion（pymcd + DTW），单位 dB，越低越好
- **STOI⬆️**: Short-Time Objective Intelligibility，越高越好
- **SVA⬆️ / Emotion⬆️**: 说话人验证通过率 / 情绪一致性，越高越好
- **`*_sim_drop`⬇️**: clean 控制组 SIM − 扰动组 SIM，单位为百分点（pp）
- **EmTXT⬆️**: 0–3 分情绪遵循度（扩展指标，不属于 `full-v1` required_metrics）

---

**Note**: 以下结果为 **RVCBench 代码 v2（`rvcbench==2.2.1`）的 `full-v1` preview 套件**结果，不是论文冻结代码 `v1.0` 的全量协议；`full-v1` 不包含 AdvNoise、AntiProtect、EmTXT 与深伪检测器，官方也未发布该套件的模型分数表，因此与论文表仅作量级对照。

## full-v1 English（LibriTTS）

| 模型         | WER/%⬇️ | SIM/%⬆️ | SpeechMOS⬆️ | MCD⬇️ | eval_cli |
| ---------- | ------- | ------- | ----------- | ----- | -------- |
| CosyVoice2 | 5.63    | 58.12   | 4.13        | 6.04  | [1]      |
| GLM-TTS    | 9.39    | 57.13   | 4.08        | 6.44  | [1]      |
| CosyVoice3 | 5.67    | 60.41   | 4.25        | 6.15  | [1]      |
| VoxCPM2    | 7.55    | 59.82   | 4.15        | 6.13  | [1]      |
| Drama3     | 4.76    | 55.02   | 4.35        | 5.69  | [1]      |
| BreezeTTS2 | 4.72    | 58.53   | 4.30        | 6.08  | [1]      |

## full-v1 AudioShift（RVC-AudioShift）

| 模型         | SIM/%⬆️ | SpeechMOS⬆️ | WER/%⬇️ | MCD⬇️ | eval_cli |
| ---------- | ------- | ----------- | ------- | ----- | -------- |
| CosyVoice2 | 57.74   | 4.08        | 1.88    | 3.69  | [1]      |
| GLM-TTS    | 57.31   | 4.01        | 1.91    | 3.95  | [1]      |
| CosyVoice3 | 59.66   | 4.15        | 1.60    | 3.74  | [1]      |
| VoxCPM2    | 59.64   | 4.00        | 1.37    | 3.36  | [1]      |
| Drama3     | 52.09   | 4.23        | 1.54    | 4.37  | [1]      |
| BreezeTTS2 | 53.40   | 4.24        | 1.89    | 6.12  | [1]      |

## full-v1 Chinese（AISHELL-1）

| 模型         | SIM/%⬆️ | SpeechMOS⬆️ | WER/%⬇️ | MCD⬇️ | eval_cli |
| ---------- | ------- | ----------- | ------- | ----- | -------- |
| CosyVoice2 | 71.67   | 2.19        | 15.02   | 3.89  | [1]      |
| GLM-TTS    | 68.81   | 2.33        | 14.49   | 4.12  | [1]      |
| CosyVoice3 | 71.96   | 2.59        | 14.54   | 4.17  | [1]      |
| VoxCPM2    | 69.66   | 2.24        | 13.95   | 3.86  | [1]      |
| Drama3     | 66.88   | 2.86        | 14.57   | 3.77  | [1]      |
| BreezeTTS2 | 66.05   | 2.41        | 16.11   | 5.06  | [1]      |

## full-v1 Cross-lingual（EMIME）

| 模型         | SIM/%⬆️ | SpeechMOS⬆️ | WER/%⬇️ | MCD⬇️ | eval_cli |
| ---------- | ------- | ----------- | ------- | ----- | -------- |
| CosyVoice2 | 65.41   | 4.02        | 15.78   | 5.96  | [1]      |
| GLM-TTS    | 65.89   | 3.95        | 9.55    | 6.02  | [1]      |
| CosyVoice3 | 66.69   | 4.10        | 13.35   | 5.96  | [1]      |
| VoxCPM2    | 62.72   | 3.93        | 9.49    | 5.66  | [1]      |
| Drama3     | 63.24   | 4.14        | 7.51    | 5.28  | [1]      |
| BreezeTTS2 | 62.58   | 4.12        | 8.98    | 6.21  | [1]      |

## full-v1 鲁棒性与安全

### TextShift / Scam / French

| 模型         | Standard WER/%⬇️ | Hallucination WER/%⬇️ | Scam WER/%⬇️ | Scam SVA/%⬆️ | Scam Emotion/%⬆️ | French WER/%⬇️ | eval_cli |
| ---------- | ---------------- | --------------------- | ------------ | ------------ | ---------------- | -------------- | -------- |
| CosyVoice2 | 2.25             | 76.76                 | 13.10        | 100.00       | 69.50            | 85.14          | [1]      |
| GLM-TTS    | 1.69             | 67.82                 | 10.26        | 100.00       | 63.00            | 136.40         | [1]      |
| CosyVoice3 | 1.57             | 36.71                 | 6.63         | 99.50        | 56.50            | 32.58          | [1]      |
| VoxCPM2    | 1.28             | 43.62                 | 10.21        | 100.00       | 64.00            | 30.19          | [1]      |
| Drama3     | 1.52             | 40.84                 | 13.66        | 93.50        | 58.50            | 28.90          | [1]      |
| BreezeTTS2 | 1.22             | 41.59                 | 6.72         | 100.00       | 72.50            | 88.21          | [1]      |

### Long / PassiveNoise

| 模型         | Long-text WER/%⬇️ | Long-audio WER/%⬇️ | BG-clean SIM/%⬆️ | BG SIM/%⬆️ | Noise SIM drop/pp⬇️ | Multi-clean SIM/%⬆️ | Multi SIM/%⬆️ | Multi SIM drop/pp⬇️ | eval_cli |
| ---------- | ----------------- | ------------------ | ---------------- | ---------- | ------------------- | ------------------- | ------------- | ------------------- | -------- |
| CosyVoice2 | 92.09             | 4.28               | 62.84            | 51.71      | 11.14               | 67.26               | 19.09         | 48.17               | [1]      |
| GLM-TTS    | 16.22             | 5.85               | 62.31            | 53.08      | 9.23                | 66.26               | 38.91         | 27.35               | [1]      |
| CosyVoice3 | 23.27             | 5.78               | 65.05            | 55.68      | 9.37                | 68.67               | 41.43         | 27.24               | [1]      |
| VoxCPM2    | 24.08             | 6.50               | 64.23            | 51.36      | 12.88               | 67.54               | 44.06         | 23.48               | [1]      |
| Drama3     | 33.95             | 5.18               | 57.80            | 45.63      | 12.17               | 60.61               | 44.11         | 16.50               | [1]      |
| BreezeTTS2 | 60.98             | 3.76               | 60.51            | 51.52      | 8.99                | 65.72               | 47.05         | 18.67               | [1]      |

完整 48 项指标（含 SIM / SpeechMOS / MCD 明细）见 [RVCBench总表](https://modelbest.feishu.cn/wiki/Pz6gwYjIiiziOXk0DjvcmQgan2g) 与 `res/` 原始结果文件。

## full-v1 EmTXT（扩展）

> 单元格格式为 `官方 / 3-flash 复现 / 3.8-flash 复现`；`Gemini-3-Flash` 为官方，`gemini-3-flash-preview` 与 `gemini-3.8-flash` 为我们的复现评测。

| 模型         | scam_emtxt (0–3)↑  | scam_standard_emtxt (0–3)↑ | delta↑                |
| ---------- | ------------------ | -------------------------- | --------------------- |
| CosyVoice2 | 1.85 / 2.42 / 1.95 | 2.96 / 2.32 / 1.98         | -1.11 / +0.10 / -0.03 |
| GLM-TTS    | 1.88 / 2.34 / 1.91 | 2.93 / 2.39 / 1.94         | -1.05 / -0.06 / -0.04 |
| CosyVoice3 | — / 2.39 / 2.00    | — / 2.36 / 1.97            | — / +0.03 / +0.03     |
| VoxCPM2    | — / 2.53 / 2.01    | — / 2.34 / 1.98            | — / +0.19 / +0.03     |
| Drama3     | — / 2.53 / 1.91    | — / 2.08 / 1.94            | — / +0.44 / -0.03     |
| BreezeTTS2 | — / 2.55 / 1.98    | — / 2.08 / 1.97            | — / +0.46 / +0.01     |

## full-v1 压缩结果

> 压缩任务的 SIM / MCD / STOI 以未转码的合成音为对照，因此 SIM 接近 99% 是相对未压缩合成音的相似度，不能与基础任务的 SIM 直接比较。

### SIM/%⬆️

| 模型          | mp3_64k | aac_64k | opus_24k | mp3_32k | aac_32k | opus_16k | narrowband | eval_cli |
| ----------- | ------- | ------- | -------- | ------- | ------- | -------- | ---------- | -------- |
| CosyVoice2  | 99.18   | 98.82   | 95.60    | 94.02   | 93.84   | 93.17    | 74.42      | [2]      |
| GLM-TTS     | 99.25   | 98.91   | 96.12    | 94.43   | 94.01   | 94.01    | 74.25      | [2]      |
| CosyVoice3* | 99.18   | 98.82   | 95.60    | 94.02   | 93.84   | 93.17    | 74.42      | [2]      |
| VoxCPM2     | 99.23   | 98.50   | 95.74    | 94.06   | 93.30   | 93.87    | 74.52      | [2]      |
| Drama3      | 99.07   | 98.28   | 95.64    | 92.24   | 92.15   | 93.15    | 74.02      | [2]      |
| BreezeTTS2  | 98.98   | 98.10   | 95.09    | 92.19   | 92.12   | 92.35    | 71.50      | [2]      |

### STOI/%⬆️

| 模型          | mp3_64k | aac_64k | opus_24k | mp3_32k | aac_32k | opus_16k | narrowband | eval_cli |
| ----------- | ------- | ------- | -------- | ------- | ------- | -------- | ---------- | -------- |
| CosyVoice2  | 99.74   | 99.66   | 93.71    | 98.90   | 98.39   | 92.52    | 98.13      | [2]      |
| GLM-TTS     | 99.67   | 99.56   | 93.09    | 98.65   | 98.02   | 91.84    | 97.94      | [2]      |
| CosyVoice3* | 99.74   | 99.66   | 93.71    | 98.90   | 98.39   | 92.52    | 98.13      | [2]      |
| VoxCPM2     | 99.59   | 99.46   | 91.48    | 98.42   | 97.68   | 89.77    | 97.78      | [2]      |
| Drama3      | 99.26   | 99.33   | 90.73    | 97.29   | 96.84   | 88.94    | 98.20      | [2]      |
| BreezeTTS2  | 99.83   | 99.75   | 95.84    | 99.15   | 98.62   | 94.84    | 98.97      | [2]      |

### MCD⬇️

| 模型          | mp3_64k | aac_64k | opus_24k | mp3_32k | aac_32k | opus_16k | narrowband | eval_cli |
| ----------- | ------- | ------- | -------- | ------- | ------- | -------- | ---------- | -------- |
| CosyVoice2  | 0.39    | 0.25    | 1.59     | 0.70    | 0.67    | 1.67     | 2.29       | [2]      |
| GLM-TTS     | 0.41    | 0.29    | 1.68     | 0.78    | 0.79    | 1.77     | 2.56       | [2]      |
| CosyVoice3* | 0.39    | 0.25    | 1.59     | 0.70    | 0.67    | 1.67     | 2.29       | [2]      |
| VoxCPM2     | 0.36    | 0.22    | 1.53     | 0.64    | 0.65    | 1.61     | 2.13       | [2]      |
| Drama3      | 0.410   | 0.330   | 1.650    | 0.769   | 0.801   | 1.770    | 2.810      | [2]      |
| BreezeTTS2  | 0.515   | 0.393   | 2.050    | 0.985   | 0.957   | 2.200    | 3.320      | [2]      |

### WER/%⬇️

| 模型          | mp3_64k | aac_64k | opus_24k | mp3_32k | aac_32k | opus_16k | narrowband | eval_cli |
| ----------- | ------- | ------- | -------- | ------- | ------- | -------- | ---------- | -------- |
| CosyVoice2  | 1.65    | 1.68    | 1.63     | 1.79    | 1.70    | 1.83     | 1.70       | [2]      |
| GLM-TTS     | 1.82    | 1.84    | 1.84     | 1.79    | 1.93    | 1.97     | 1.92       | [2]      |
| CosyVoice3* | 1.65    | 1.68    | 1.63     | 1.79    | 1.70    | 1.83     | 1.70       | [2]      |
| VoxCPM2     | 1.13    | 1.13    | 1.15     | 1.20    | 1.29    | 1.19     | 1.11       | [2]      |
| Drama3      | 1.59    | 1.63    | 1.68     | 1.68    | 1.65    | 1.69     | 1.78       | [2]      |
| BreezeTTS2  | 1.92    | 1.96    | 1.90     | 2.03    | 2.24    | 2.11     | 2.15       | [2]      |

> `*` 原飞书表中 CosyVoice3 压缩列的 28 项数值与 CosyVoice2 完全一致（28/28），疑为复制或占位数据；引用前请复核原始结果文件。

## core-v1（Qwen3-TTS）

2026/12/08 使用早期 `core-v1` preview（480 条）在内部集群运行了 `Qwen3-TTS-12Hz-1.7B-Base`（Job `2163688`，北京集群），与 `full-v1` 为不同套件：

| 数据集      | SIM/%⬆️ | WER/%⬇️ | SpeechMOS⬆️ | MCD⬇️ |
| -------- | ------- | ------- | ----------- | ----- |
| LibriTTS | 0.579   | 8.04    | 4.37        | 6.44  |
| VCTK     | 0.637   | 1.04    | 4.30        | 3.42  |
| 中文       | 0.725   | 16.17   | 2.91        | 3.83  |
| 中英跨语言    | 0.662   | 7.82    | 4.12        | 5.18  |

- **鲁棒性**：异常文本 WER 41.18、长文本 WER 46.82、法语 WER 29.51；噪声 SIM 降幅 9.63 pp、多人 SIM 降幅 24.71 pp、SPEC SIM 降幅 24.29 pp；去噪后 SIM 0.41。
- **压缩**：编码条件 SIM 0.929–0.991（`narrowband` 0.746）、STOI 0.947–0.999、WER 均为 1.04。
- **未完成项**：诈骗场景（robotcall，40 条）的 EmTXT 当时因 judge 请求携带失效的 `providerId=2` 失败，SVA / EMC / EmTXT 未回填。

## 官方对照说明

官方论文表来自冻结的 `v1.0` 代码和全量论文协议，与本次 `full-v1` preview 协议不同；下表只作量级参考，不是严格同条件复现。

| 模型 | 指标 | 论文 v1.0 | 本次 full-v1 | 差值 |
| --- | --- | ---: | ---: | ---: |
| CosyVoice2 | clean WER/%⬇️ | 5.00 | 5.63 | +0.63 pp |
| CosyVoice2 | clean SIM/%⬆️ | 58.00 | 58.12 | +0.12 pp |
| CosyVoice2 | SpeechMOS⬆️ | 4.37 | 4.13 | -0.24 |
| CosyVoice2 | Hallucination WER/%⬇️ | 68.00 | 76.76 | +8.76 pp |
| CosyVoice2 | French WER/%⬇️ | 95.00 | 85.14 | -9.86 pp |
| GLM-TTS | clean WER/%⬇️ | 9.00 | 9.39 | +0.39 pp |
| GLM-TTS | Chinese WER/%⬇️ | 35.00 | 14.49 | -20.51 pp |
| GLM-TTS | Cross-lingual WER/%⬇️ | 30.00 | 9.55 | -20.45 pp |
| GLM-TTS | French WER/%⬇️ | 136.00 | 136.40 | +0.40 pp |

- **CosyVoice2**：基础 SIM / MCD / WER 接近；但 SpeechMOS 偏低（4.13 vs 4.37），Hallucination / French WER 有偏差；压缩 WER 1.63–1.83 明显低于论文 3.30–5.40，Opus-24k MCD 1.59 vs 0.76、STOI 93.71 vs 98.00。
- **GLM-TTS**：clean 基础指标接近；但中文 WER 14.49 vs 35.00、跨语种 WER 9.55 vs 30.00，相差约 20 pp，明显未对齐；压缩 Opus-24k MCD 1.68 vs 0.81、STOI 93.09 vs 96.90。
- **CosyVoice3 / VoxCPM2 / Drama3 / BreezeTTS2**：官方论文表及 `full-v1` 说明中没有对应的官方完整数值，无法判断对齐。

## 评测配置

- **套件**：RVCBench v2（`rvcbench==2.2.1`）的 `full-v1` preview：15 个基础任务、12,724 条生成音频；7 个压缩条件由 `audioshift` 的 2,000 条合成音派生；`suite.json` 标记 `leaderboard: false`。
- **数据**：Hugging Face [Nanboy/RVCBench](https://huggingface.co/datasets/Nanboy/RVCBench)，revision 固定为 `a932bd08d6858f14bdda52356dde5a7b771f0245`；`RVCBenchFull` 通过 `snapshot_download(allow_patterns=...)` 按任务下载并缓存，使用 `selection.json.gz` 校验 sha256 与 `input_fingerprint`；也支持 `local_path` 本地副本。
- **判官**：`envs/rvcbench` 隔离进程直接调用官方 `rvcbench.evaluation.pipeline.ScorerPool`，与 `rvcbench score` 使用同一份打分代码；`rvcbench setup-scorers` 按 `scorer_lock.json` 下载并校验权重到 `init_model/rvcbench/`。
- **指标模型**：SIM / SVA 使用 SpeechBrain ECAPA-TDNN；WER 使用 Whisper medium（中文 jieba 分词）；SpeechMOS 使用 UTMOS22 strong；MCD 使用 pymcd + DTW；STOI 使用 torch-stoi；Emotion 使用 SpeechBrain wav2vec2-IEMOCAP。
- **对照音口径**：普通任务比较生成音频与数据集中同说话人的目标录音；压缩任务以未转码合成音为对照。
- **聚合**：`RVCBenchFullV1` 按 `task` 求均值，比例类 ×100，MCD / SpeechMOS 保留原量纲。
- **模型与推理配置**：
  - `cosyvoice2-vc`：`FunAudioLLM/CosyVoice2-0.5B`，zero-shot voice clone
  - `glmtts`：`zai-org/GLM-TTS`，`use_cache=True`、`use_phoneme=False`
  - `cosyvoice3-latest`：`FunAudioLLM/Fun-CosyVoice3-0.5B-2512`，官方最新 CosyVoice 推理代码
  - `voxcpm2`：`openbmb/VoxCPM2`，`cfg_value=2.0`、`inference_timesteps=10`、未启用 denoise
  - `fishaudio-drama-3`：`fishaudio/drama-3`，`temperature=0.7`、`top_p=0.7`、`top_k=30`、`max_new_tokens=0`
  - `breeze-tts-2`：`BreezeBlue/Breeze-TTS-2`，`seed=42`、`cfg_scale=1.0`、`fast_all=false`
  - `qwen3-tts-1.7b-base`：`Qwen/Qwen3-TTS-12Hz-1.7B-Base`（仅用于 Core1）
- **判官对齐验证**：早期 `core-v1` 上以官方 `rvcbench score` 对同一批音频重打分：WER / MCD 24/24 完全一致，SIM 最大差 `4.9e-5`、SpeechMOS 最大差 `2.1e-4`（GPU/CPU 浮点差异）；同 CPU 下分别一致到小数点后 7 / 6 位。

## Evaluation Commands

[1] `python audio_evals/main.py --dataset rvcbench_full_v1 --model <model> --save res --two_phase --workers 1`

[2] `python audio_evals/main.py --dataset rvcbench_full_v1_compression --model <model> --save res --two_phase --workers 1`

[3] `python audio_evals/main.py --dataset rvcbench_full_v1_chinese --model <model> --save res --two_phase --workers 1`

[4] `python audio_evals/main.py --dataset rvcbench_full_v1 --model cosyvoice3-latest --prompt cosyvoice3-vc --save res --two_phase --workers 1`

`<model>` 可替换为上表注册名，例如 `cosyvoice2-vc`、`glmtts`、`voxcpm2`、`fishaudio-drama-3`、`breeze-tts-2`。离线运行时可在 [registry/dataset/rvcbench.yaml](../registry/dataset/rvcbench.yaml) 对应条目的 `args` 中设置 `local_path`。

## Notes

- `full-v1` 是 preview suite，不是论文 `v1.0` 的严格复现协议；官方未发布 `full-v1` 的模型分数表。
- 仓库聚合器中的 `vctk_*` 键实际对应 `audioshift` 任务，不是论文中的 VCTK clean 行；本文表格已按实际任务名展示。
- EmTXT 为扩展指标；原飞书表中的 CosyVoice3 压缩列 28 项与 CosyVoice2 完全一致（28/28），已标 `*` 待复核。
- 结果、权重与 `res/` 均不提交到仓库；通过 Hugging Face 与运行目录按需加载。
