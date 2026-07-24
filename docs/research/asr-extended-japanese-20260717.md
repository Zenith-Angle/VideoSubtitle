# 日语 ASR 扩展基准证据报告（2026-07-17）

## 结论先行

在本次固定视频和固定日语推理条件下，SenseVoice 是当前工程选择。这个结论是
“本视频条件下的工程胜出”，不是日语识别的通用最优，也不是人工真值意义上的
准确率结论。当前没有可靠的人工日文逐字真值，因此本报告不报告 CER、WER，
也不把字符数、中文参考字幕重合或 coverage proxy 当作准确率。

SenseVoice 在 360 秒开发窗、300 秒选择窗、300 秒未见 holdout 和整段视频上都
完成了本地推理；整段视频的两次 timed run 中位 wall time 为 33.615 秒，对应
RTF 0.01243，得到 7,585 个非空白字符和 876 段。选择窗的
单人银标代理加权错误为 SenseVoice 26、Kotoba v2.2 64；这只是代理评估，不能
替代日文真值。

权重微调没有进行：没有可靠日文标签，继续训练无法形成可审计的监督目标。本次
只做本地推理、固定窗适配、模型输出适配和结构风险检查；runner 不做 VAD，也不
把固定窗再次端到端切分。

## 试验边界

- 测试视频时长：`2703.933833` 秒，报告中约写为 `2703.934` 秒。
- 源语言固定为日语：所有本 runner 命令均使用 `--language ja`。
- 开发集：`cache/asr_research_20260717/fixture-v2`，12 个 30 秒窗口，共 360 秒。
- 选择集：10 个 30 秒窗口，共 300 秒；holdout：10 个窗口，共 300 秒。
- 音频为准备好的本地 16 kHz、单声道 WAV；视频、音频、转录原文、中文参考和
  绝对路径均不写入本报告。
- 新 runner 输出的是脱敏 `summary.json` 和敏感文本隔离的 `transcripts.json`。
  本报告只读取 summary、manifest 和已有研究摘要，不复制任何转录句子。
- `timestamp_origin` 必须如实记录为 `model_native`、`ctc_window`、`vad_window`
  或 `unknown`；整窗文本不冒充原生时间戳。

资源字段是每轮开始/结束时的 RSS 与 NVIDIA 状态采样，不是严格的进程峰值或
显存峰值。不同候选在不同本地 Python/依赖环境中运行，摘要中的依赖版本必须
和结果一起看，不能把不同环境的 wall time 当成实验室级硬件基准。

GPU 实测设备为 NVIDIA GeForce RTX 4070 Laptop GPU（8,188 MiB）。SenseVoice、
Kotoba、ReazonSpeech Zipformer/HuBERT 和 faster-whisper 使用 CUDA 路径；测试前
一次快照约有 5.6 GiB 空闲显存。本次安装的 sherpa-onnx 仅编译了
`CPUExecutionProvider`，传入 `cuda` 时明确打印回退 CPU，因此 Parakeet、
ReazonSpeech k2 v2 和 Qwen3-ASR 0.6B 按 CPU 记录，不伪报为 GPU。后几项已经
触发漏识或重复门禁；CUDA provider 复测可能改善速度，但当前没有证据证明它会
改变这些质量结论。

## 当前固定窗结果

以下 RTF 由两次 timed run 的 wall time 中位数除以音频总时长得到。字符数为
summary 的 `non_whitespace_chars`，不是准确率。

| 候选 | 开发集（360 s） | 结构/时间戳观察 | 结论 |
| --- | --- | --- | --- |
| SenseVoice | 6.955 s；RTF 0.01932；846 字；111 段 | 无 invalid timestamp；开发窗未触发空输出或严重重复门禁 | 当前工程胜出 |
| Kotoba Whisper v2.2 | 4.899 s；RTF 0.01361；543 字；12 段 | 无 invalid timestamp；文本量明显少于 SenseVoice，存在漏识；时间戳为 `unknown` | 速度快，完整性不足 |
| NVIDIA Parakeet TDT-CTC int8 | 22.039 s；RTF 0.06122；236 字；178 段 | `model_native`，时间戳合法；文本量严重不足 | 拒绝，严重漏识 |
| Qwen3-ASR 0.6B int8 | 69.437 s；RTF 0.19288；1,031 字；12 段 | 两个开发窗出现严重重复；最高 8-gram 重复比例约 0.814，另有最大相同字符 run 75 | 拒绝，慢且结构风险高 |
| faster-whisper `large-v3` | 51.040 s；RTF 0.14178；780 字；88 段 | 2 个窗口出现相邻实质重复；1 个窗口时间戳越界；推理产物 `status=ok`，但 Python 进程退出码为 1 | 拒绝，慢于 SenseVoice 且未通过时间戳门禁 |
| faster-whisper `large-v3-turbo` | 23.021 s；RTF 0.06395；当前文件 997 字 | 1 个窗口时间戳非法；多个窗口出现严重循环/相邻实质重复 | 拒绝结构门禁 |

large-v3-turbo 的当前 `summary.json`/`transcripts.json` 按非空白字符重算均为
997 字，而历史验收记录采用 992 字。两者的计数口径差异尚未定位；本表以当前
可复核文件的 997 为准，仅把 992 保留为历史口径，不据此夸大或压低候选。

### 选择集

在 300 秒选择窗上，SenseVoice wall time 为 6.78 秒、834 字；Kotoba v2.2 为
4.33 秒、474 字。单人银标代理的加权错误为 SenseVoice 26、Kotoba 64。该银标
来自中文参考/人工代理比较，不能解释为 CER/WER，也不能证明 SenseVoice 在所有
日语材料上更准确。

### 未见 holdout

SenseVoice 在 300 秒 holdout 上为 6.682 秒、986 字、98 段，时间戳全部合法。
有 1 个空窗；对应的 holdout reference manifest 也记录该窗口无对白，因此这是
符合音频条件的空输出，不应当改写成漏识。holdout 结果在模型和切分策略冻结后
才读取，不用于权重调优。

### 整段视频

SenseVoice full run 使用同一日语固定条件，两次 timed run 的 summary 中位数为
33.615 秒，平均 RTF 0.01243，输出 7,585 字、876 段；时间戳检查通过。full 的
fixture manifest hash 为
`4a538bcf2008919b62589027806b87abdaddd4e29e0da0dcd2ffd08c29d1fe69`。

## 正式三预设控制与扩展候选矩阵

旧研究缓存 `cache/asr_research_20260717/full-raw-asr/` 还保留了三套正式生产
预设的整段控制。它们使用旧 runner 的 ASR 秒数和机械指标，不能与新 runner 的
固定窗 wall time 直接横比，但可以作为正式 preset 的结构控制：

| 正式预设 | 旧整段 ASR 秒数 | 段数/非空白字符 | 结构证据 | 当前处理 |
| --- | ---: | ---: | --- | --- |
| SenseVoice optimized | 62.06 | 876 / 7,597 | 8-gram 重复 0.0399；最大相同字符 run 7；13 个相邻重复 cue | 与新 runner 结果一致地保留为 incumbent |
| `large-v3-turbo` | 96.17 | 550 / 4,025 | 77 段超过 7 s；8-gram 重复 0.1435；最长相同 cue run 8 | 结构门禁失败 |
| WhisperX + Silero | 103.37 | 70 / 7,056 | 63/70 段超过 7 s；8-gram 重复 0.4912；最大相同字符 run 212 | 分段和循环风险，拒绝 |

扩展候选状态如下。没有当前固定窗 JSON 的候选明确标为待补，不填入推测结果。

| 候选 | 当前证据 | 版本/状态 | 许可证注意事项 |
| --- | --- | --- | --- |
| Qwen3-ASR 1.7B | 旧研究文档记录其为 challenger，12 个整窗段、949 字、约 81.343 s；开发门禁拒绝；本批 `asr_extended_20260717` 没有新 summary | 旧结果，不作为新 runner 数值 | 旧文档记录 Apache-2.0；分发前仍需核对模型卡和具体权重 |
| Fun-ASR-Nano-2512 | 旧文档记录两窗触发重复停止门禁，未获准整段运行；本批无新 summary | 未通过开发停止门禁 | 旧文档记录 Apache-2.0；HF revision 下载不确定，ModelScope `master` 不是稳定 revision，待核具体资产 |
| Parakeet TDT-CTC 0.6B Japanese | 新 runner dev：22.039 s、RTF 0.06122、236 字、178 段；固定窗时间戳合法但严重漏识 | 拒绝 | 旧文档记录 CC-BY-4.0，分发需要署名；核对具体 sherpa 转换权重条款 |
| ReazonSpeech k2 v2 int8 | smoke：0.890 s，2 字、2 段，`model_native`；输出量不足以作为可用字幕 | 仅 smoke，不进入质量结论 | 上游模型卡为 Apache-2.0；转换资产分发前仍需保留声明 |
| ReazonSpeech Zipformer rs35kh | smoke：0.1565 s，2 字、1 段，`ctc_window`；输出量不足 | 仅 smoke | 上游模型卡为 Apache-2.0 |
| ReazonSpeech HuBERT rs35kh | smoke：0.0935 s，4 字、1 段，`ctc_window`；输出量不足 | 仅 smoke | 许可证待核 |
| Kotoba Whisper v2.2 | 新 runner dev/selection：4.899/4.328 s，543/474 字；selection 代理错误高于 SenseVoice | 兼容性 fallback，未选为 incumbent | 模型卡为 Apache-2.0 |
| Qwen3-ASR 0.6B int8 | 新 runner dev：69.437 s、RTF 0.19288、1,031 字；两个窗口严重重复 | 拒绝 | 上游 Qwen3-ASR 0.6B 为 Apache-2.0；本次 sherpa 转换资产仍需保留上游声明 |
| Whisper large-v3（非 turbo） | 新 runner dev：51.040 s、RTF 0.14178、780 字、88 段；1 个非法时间戳，2 个窗口相邻重复 | CUDA 实测后拒绝 | 本次 Systran CTranslate2 转换模型卡为 MIT |

SenseVoice、`large-v3-turbo` 和 Kotoba v2.2 的新 runner model revision 已写入
各自 summary；例如 SenseVoice 为
`iic-SenseVoiceSmall-local-202605-clamp300`，large-v3-turbo 为
`0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf`，Kotoba v2.2 为
`9d33482a0eb9b57f1ad80708e8ac5538246d8355`。SenseVoice 本地标签对应的上游
精确 commit 在旧文档中明确不可得；不要把本地标签写成上游可复现版本。

## 方法与实现边界

`scripts/run_extended_asr_benchmark.py` 的固定契约为：

1. 只读取现有 manifest 和 WAV，验证 fixture hash、时长边界、非重叠窗口和目录
   包含关系；不上传、不联网、不下载。
2. 每个 adapter 只 load 一次；默认 1 次 warmup、2 次 timed。warmup 只用于预热，
   不进入 timed 中位数和波动率；最终只写最后一次 timed 的文本。
3. 每轮记录 wall seconds、RTF、RSS 与 NVIDIA 状态的 start/end 快照；遥测失败
   写 `null` 或空值，不让识别失败。
4. `summary.json` 只保留 profile、revision、依赖版本、fixture/model fingerprint、
   load 时间、timing、资源和每窗口聚合指标；敏感文本仅在 `transcripts.json`。
5. 结构风险包括空输出、重复 8-gram 比例、最大相同字符 run、相邻实质重复和
   时间戳合法性。整窗 CTC 输出标 `ctc_window`，没有可靠 chunk timestamp 的
   文本模型标 `unknown`；不伪装成 `model_native`。

因此，本次结果回答的是“在同一固定窗和本地运行约束下，哪个候选更适合当前字幕
工程链路”，不是“哪个模型的日语 CER 最低”。

## 可复现命令

以下命令使用仓库相对路径，模型必须已经存在于 `models/` 或 `cache/`；runner
不会下载缺失权重。输出目录应使用新的 cache 子目录，或明确加 `--force` 覆盖
已有结果。

```powershell
# 只读检查已有结果
python -m json.tool cache/asr_extended_20260717/dev/sensevoice/summary.json
python -m json.tool cache/asr_extended_20260717/full/sensevoice/summary.json

# SenseVoice：固定日语、1 warmup、2 timed
python scripts/run_extended_asr_benchmark.py `
  --fixture-dir cache/asr_research_20260717/fixture-v2 `
  --output-dir cache/asr_extended_20260717/repro/sensevoice `
  --profile sensevoice `
  --model-path models/sensevoice `
  --model-revision iic-SenseVoiceSmall-local-202605-clamp300 `
  --language ja --device cuda:0 --warmup-runs 1 --timed-runs 2

# faster-whisper large-v3-turbo；仅当本地模型路径已核实
python scripts/run_extended_asr_benchmark.py `
  --fixture-dir cache/asr_research_20260717/fixture-v2 `
  --output-dir cache/asr_extended_20260717/repro/large-v3-turbo `
  --profile faster-whisper `
  --model-path models/large-v3-turbo `
  --model-revision 0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf `
  --language ja --device cuda --warmup-runs 1 --timed-runs 2

# sherpa CTC 的组成文件示例；四个路径都必须在 models/ 或 cache/ 内
python scripts/run_extended_asr_benchmark.py `
  --fixture-dir cache/asr_research_20260717/fixture-v2 `
  --output-dir cache/asr_extended_20260717/repro/parakeet `
  --profile sherpa-onnx-ctc `
  --model-path cache/<local-ctc-model> `
  --tokens cache/<local-tokens> `
  --model-revision <local-revision> `
  --language ja --device cpu --provider cpu --warmup-runs 1 --timed-runs 2
```

`<local-...>` 是必须由执行者替换的本地已核实路径，不是模型下载地址。transducer
另需 `--encoder`、`--decoder`、`--joiner`；Qwen3-ASR sherpa 适配另需其
`--conv-frontend`、`--encoder`、`--decoder`、`--tokenizer` 组成文件。

## 证据索引与未决事项

- 新 runner 结果：`cache/asr_extended_20260717/**/{summary,transcripts}.json`。
- 开发、选择、holdout、full 的 fixture hash 分别写在对应 summary 的
  `fixture_manifest_sha256`；full SenseVoice hash 为
  `4a538bcf2008919b62589027806b87abdaddd4e29e0da0dcd2ffd08c29d1fe69`。
- holdout 中文参考仅用于确认空窗条件和银标代理，不是日语 ASR 真值；其 manifest
  记录 97 个参考 cue，其中第一个 holdout 窗口无对白。
- 正式三预设的旧整段控制：`cache/asr_research_20260717/full-raw-asr/` 和
  `docs/research/asr-translation-20260717.md`。
- 新 runner 的实现和安全边界：`scripts/run_extended_asr_benchmark.py`。

仍需后续补齐的事项：所有候选用于发布的最终许可证核查、large-v3-turbo
992/997 字符计数差异的来源、
第二个独立视频 fixture，以及任何权重微调实验所需的可靠日文标注。当前证据不
支持把 SenseVoice 改写成通用日语最优，也不支持把任何中文代理分数写成 CER/WER。
