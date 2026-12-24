# RVCBench full-v1 接入说明

RVCBench（NeurIPS 2026，arXiv 2602.00443，pip 包 `rvcbench`）是零样本语音克隆的
**鲁棒性**基准。本仓接入的是其 `full-v1` preview 套件：

- 15 个基础任务，共 12,724 条（audioshift / textshift / english-libritts / chinese /
  crosslingual / french / longtext / longaudio / background / multispeaker 等）；
- 7 个由 `audioshift` 的合成音派生、对合成音做转码或窄带处理的 compression 条件；
- `suite.json` 中 `leaderboard: false`，属于预览套件，分数不是 leaderboard 结果；
  不包含深伪检测器、EmTXT 和 AdvNoise/AntiProtect。

## 链路

```
registry/dataset/rvcbench.yaml      RVCBenchFull（按任务读取 vendored manifest）
        ↓ 音频按需从 HuggingFace `Nanboy/RVCBench` 下载并按 HF cache 缓存
        ↓ prompt: voice-clone（text / WavPath / prompt_text）
被测模型（voxcpm2 / cosyvoice3 / indextts2.5 ...）→ 合成音
        ↓
registry/evaluator/rvcbench.yaml    rvcbench-suite（按 task 列路由）
                                    / rvcbench-core / rvcbench-scam
                                    / rvcbench-compression（7 个带后缀的压缩指标组合）
        ↓ agg: rvcbench-full-v1（合并入口）/ mean（单任务）
        ↓ audio_evals/evaluator/rvcbench.py → models/rvcbench_scorer.py（JSON 协议）
envs/rvcbench 隔离进程              audio_evals/lib/rvcbench/main.py，包着 rvcbench 官方 ScorerPool
```

打分代码与权重都来自 rvcbench 包（`rvcbench.evaluation.pipeline` + `scorer_lock.json`
锁定的 sha256），单条分数口径与 `rvcbench score` 一致。唯一差别是随机种子：套件对每条
样本按 sample id 派生种子，这里与 `rvcbench.metrics` 一样固定 `42`，只影响 Whisper 解码
退化到采样的情况。

| 指标 | 判官 | 方向 | 聚合显示 |
| --- | --- | --- | --- |
| sim / sva | SpeechBrain ECAPA-TDNN（Voxceleb） | 高好 | `sim(%)`、`sva(%)`（通过率） |
| wer | Whisper medium，小写去标点，中文 jieba 分词 | 低好 | `wer(%)` |
| speechmos | UTMOS22 strong（tarepan/SpeechMOS） | 高好，1–5 | `speechmos` |
| mcd | pymcd DTW 梅尔倒谱失真（dB） | 低好 | `mcd` |
| stoi | torch-stoi，16k | 高好，0–1 | `stoi(%)` |
| emotion | SpeechBrain wav2vec2-IEMOCAP 四分类一致 | 高好 | `emotion(%)` |

**对照音口径**（与 `rvcbench score` 相同）：普通任务里 SIM/MCD/STOI 的对照是数据集中
**同说话人的目标录音**（`target_wav` 列），不是喂给模型的提示音；压缩任务以**未转码的
合成音**为对照，衡量后处理退化。

## 数据与权重

**套件清单与数据集音频**：full-v1 的 `suite.json`、`*.metadata.json.gz` 和
`*.selection.json.gz` 由官方 pip 包 `rvcbench==2.2.1` 提供，位于包内
`rvcbench/suites/full_v1/`（仓库不再 vendored 这些文件）。主进程只读清单，不需要
rvcbench 的打分依赖：

- 已安装 `rvcbench`（建议 `pip install --no-deps rvcbench==2.2.1`）时直接读取包内目录；
- 或复用已建好的 `envs/rvcbench` 里的 `rvcbench` 包目录；
- 两者都没有时，首次加载会自动执行
  `pip download --no-deps rvcbench==2.2.1`，只解压其中的 `suites/full_v1` 到
  `init_model/rvcbench/suites/full_v1`；
- 也可用 `RVCBENCH_SUITE_DIR` 或 dataset 的 `suite_dir` 显式指定。

（`--no-deps` 避免把 `rvcbench` 的 torch 等基础依赖带入主环境；实际打分依赖仍在
隔离环境 `envs/rvcbench` 里。）

`RVCBenchFull` 按任务读取包内 manifest，并按官方 `rvcbench.benchmark.submission` 的
方式从 HuggingFace 数据集 `Nanboy/RVCBench`（revision 固定在 `suite.json` 的
`hf_revision`）取音频：

- 用 `snapshot_download(allow_patterns=...)` 只拉取当前任务 manifest 引用的文件，
  遇 429 自动重试，缓存由 `huggingface_hub` 管理（`HF_HOME`，默认
  `~/.cache/huggingface`）；
- 加载后用 `*.selection.json.gz` 校验每条 prompt/target 的 sha256，完整任务还会校验
  `input_fingerprint`（与官方 `_task_samples` 一致）；
- 离线/大套件可把同布局的 `Nanboy/RVCBench` 本地副本通过 dataset args 的
  `local_path` 传入（等价官方的 `--data-root`，目录下为 `VCTK/audios/...`、
  `Libritts/audios/...` 等）。

**打分器权重**：`rvcbench-scorer` 首次启动时在隔离环境 `envs/rvcbench` 内调用官方
`rvcbench setup-scorers`，按 `scorer_lock.json` 下载并校验 sha256，默认缓存到
`init_model/rvcbench`：

```text
init_model/rvcbench/
├── assets/
│   ├── spkrec-ecapa-voxceleb/
│   ├── emotion-native/
│   ├── wav2vec2-base/<rev>/
│   └── speechmos/<rev>/
└── cache/whisper/medium.pt
```

离线环境可提前在能联网的机器上把该目录同步过来，并把 `registry/model/rvcbench.yaml`
的 `asset_dir` 改为已有目录。隔离环境由 `audio_evals/lib/rvcbench/requirements.txt`
创建。

## 运行

```bash
# 合并入口：15 个基础任务一次跑完（12,724 条）
python audio_evals/main.py --dataset rvcbench_full_v1 --model voxcpm2

# 压缩条件：audioshift 2,000 条合成音 × 7 种转码 / 窄带处理
python audio_evals/main.py --dataset rvcbench_full_v1_compression --model voxcpm2

# 只跑某个任务（CLI 调试）
python audio_evals/main.py --dataset rvcbench_full_v1_chinese --model voxcpm2
```

任务默认评估器就是套件口径，**不要**用 `--evaluator rvcbench-all` 或 simo / whisper
之类的通用判官替换默认评估器——那样分数口径就不是 RVCBench 了。

## 合并入口的指标（聚合器 rvcbench-full-v1）

聚合器按行里的 `task` 列分别求均值，输出逐任务指标；比例类一律 ×100 带 `(%)`，
`mcd`（dB）与 `speechmos`（1–5）保持原值（见 `audio_evals/agg/scale.py`）。

| 键 | 含义 |
| --- | --- |
| `wer(%)` `sim(%)` `speechmos` `mcd` | 干净集 english-libritts 的四个基础指标，`wer(%)` 为主分 |
| `vctk_sim(%)` `vctk_speechmos` `vctk_err(%)` `vctk_mcd` | audioshift（VCTK 口音 / 性别 / 年龄） |
| `zh_sim(%)` `zh_err(%)` `zh_speechmos` `zh_mcd` | 中文 |
| `crosslingual_*` `fr_*` | 跨语种与法语 |
| `hallucination_*` `textshift_standard_*` | 脏文本与幻觉对照 |
| `longtext_*` `longaudio_*` | 长文本 / 长参考音 |
| `scam_*` `scam_standard_*` | 诈骗文本与正常对照（含 `sva(%)`、`emotion(%)`） |
| `background_*` `background_clean_*` `multispeaker_*` `multispeaker_clean_*` | 被动噪声 / 多说话人扰动及干净对照 |
| `noise_sim_drop(%)` `multispeaker_sim_drop(%)` | 扰动相对干净对照的 SIM 降幅，越大越不鲁棒 |
| `task_count` | 本次实际跑到的任务数（15 为完整基础集） |

单任务数据集仍用 `mean` 聚合：普通任务输出 `sim(%)` / `speechmos` / `wer(%)` / `mcd`，
两个诈骗任务额外带 `sva(%)` / `emotion(%)`。压缩任务通过 `rvcbench-compression`
（Ensemble）一次产出 7 组带后缀的 `stoi(%)` / `mcd` / `sim(%)` / `wer(%)`
（后缀为 `mp3_64k`、`aac_64k`、`opus_24k`、`mp3_32k`、`aac_32k`、`opus_16k`、`narrowband`）。

## 已知取舍

- `full-v1` 是 preview 套件，论文协议与包内套件存在差异时以 `suite.json` 为准，
  不要将合并分数直接与论文表格并排比较。
- 官方 full-v1 的 `required_metrics` 不含 EmTXT、深伪检测器、AdvNoise/AntiProtect；
  本接入不做 fake 指标。
- `crosslingual` 一半 EN→ZH 一半 ZH→EN，混合在一个任务里；被测模型需要中英都会。
- 长文本 / 长音频任务（longtext / longaudio）打分较慢，`rvcbench-scorer` 默认
  超时 3600s（见 `registry/model/rvcbench.yaml`）。
