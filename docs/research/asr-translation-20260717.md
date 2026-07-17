# ASR and Translation Pipeline Research - 2026-07-17

## Scope

This work evaluates a faster and more accurate local-first Japanese subtitle
pipeline. The current test fixture contains sensitive media, so tracked files
must never contain media, audio clips, subtitle text, model responses, API
credentials, or absolute source paths.

The initial conclusion is limited to the supplied 45-minute test fixture. It
must not be generalized to all Japanese film content without a broader held-out
set.

## Recovery points

- Branch: `codex/asr-translation-research-20260717`
- Pre-research workspace checkpoint: `c99adbd`
- Generated experiment data: `cache/asr_research_20260717/` (Git-ignored)
- Rollback method: revert individual experiment or integration commits. Do not
  rewrite or reset the pre-research checkpoint.

## Privacy and safety gates

- Local model downloads are allowed.
- The supplied media and audio remain local and must never be uploaded.
- The user explicitly authorized sending derived Japanese subtitle text to the
  configured DeepSeek API. This authorization does not include video, audio,
  the reference Chinese subtitle, telemetry, or another cloud evaluator.
- Logs and tracked reports use hashes, neutral clip labels, aggregate metrics,
  and redacted error classes only.
- ASR models and aligners run in separate processes and release GPU memory
  between candidates. OOM fallback configurations are recorded as distinct
  candidates, never merged into the requested configuration's result.
- Experiment writers use atomic file replacement and never recursively delete
  a directory.

## Observed baseline

- Hardware: RTX 4070 Laptop GPU (8,188 MiB), Ryzen 9 7940HX, 31.2 GiB RAM.
- Existing local ASR: SenseVoiceSmall + FSMN VAD, faster-whisper
  `large-v3-turbo`, and WhisperX.
- Historical full-film run: SenseVoice completed in about 302 seconds with
  higher Japanese reference coverage than `large-v3-turbo`, which completed in
  about 597 seconds. This is historical evidence, not a result on the current
  fixture.
- The release translation profile uses `deepseek-v4-flash`. The experiment
  runner forces thinking off, uses one worker, has no automatic local fallback,
  and requires an explicit `--execute` plus request/token limits.
- Test baseline before new edits: 133 tests passed and one pre-existing test
  failed because its planner mock does not accept the production
  `progress_callback` keyword.

## Candidate shortlist

1. Qwen3-ASR-1.7B plus Qwen3-ForcedAligner-0.6B.
   - Official repository: https://github.com/QwenLM/Qwen3-ASR
   - Model: https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf
   - Aligner: https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf
   - License: Apache-2.0. Japanese accuracy and peak 8 GiB GPU usage still need
     local verification.
2. Fun-ASR-Nano-2512 (standard Japanese/Chinese/English checkpoint).
   - Model: https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512
   - Runtime: https://github.com/modelscope/FunASR
   - License: Apache-2.0. Native timestamp output is not yet a documented stable
     capability, so text and VAD timing are scored separately.
3. NVIDIA Parakeet TDT-CTC 0.6B Japanese.
   - Model: https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja
   - License: CC-BY-4.0. Public Japanese CER evidence is strong, but native
     Windows/NeMo deployment cost is higher and attribution would be required.
4. Kotoba Whisper v2.0 as the low-risk compatibility fallback.
   - Model: https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0
   - License: Apache-2.0.

SenseVoiceSmall remains the incumbent in every comparison. Whisper
`large-v3-turbo` remains a historical control, not the assumed winner.

## Evaluation contract

### ASR

- Use the same 16 kHz mono PCM clips for model-only comparison.
- Run each model's recommended long-audio path separately to measure the full
  pipeline, keeping VAD results distinct from recognition results.
- Force source language to Japanese for the supplied fixture.
- Record cold-start time, real-time factor, peak GPU/RAM, segment coverage,
  silence hallucinations, repeated text, and timestamp monotonicity.
- The supplied Chinese subtitle is not Japanese verbatim truth. Reference
  overlap and cross-language consistency are proxy metrics only. A winner
  requires blinded review of a locally corrected held-out subset.

### Translation and subtitle processing

- Existing cached outputs may be compared only when source hash, prompt,
  provider, model, and failure policy are known.
- The first comparison is an explicit bundle test: current planner-enabled
  pipeline versus a conservative pipeline with no generative pre/post rewrite.
  It does not claim which individual planner subfeature caused a difference.
- Follow-up ablations isolate pre-plan, post-plan, and predictive completion
  only if the bundle test justifies them.
- Every candidate must preserve stable cue identity, order, timeline, and a
  traceable actual provider/model. Silent fallback results are invalid.
- Prefer the fastest candidate only after it clears completeness and blinded
  quality gates.

## Pre-registered stop conditions

- Stop a model run on OOM, repeated process crashes, GPU temperature/resource
  instability, less than 20 GiB free experiment storage, or invalid timestamps.
- Stop an unattended translation run on unexpected external network access,
  untraceable fallback, repeated empty responses, or exhausted request budget.
- Do not change global defaults from one film result. Integrate a conservative
  preset with compatibility migration first; broader defaults require a second
  held-out fixture.

## Pending evidence

- Full dependency/license inventory for any model selected for distribution.
- Failure-injection and restart/resume evidence.
- Cloud translation comparison, only if the user explicitly permits sending
  derived Japanese subtitle text to the configured provider.
- A second held-out fixture before promoting fixture-specific findings to a
  universal default.

## Current-fixture evidence

The user confirmed the test directory and confirmed that its existing Chinese
subtitle is the final-output quality floor. It is not a Japanese verbatim ASR
reference. The baseline contains 873 cues, no overlaps or invalid durations,
13 cues with kana residue, 70 reading-speed warnings, and 53 line-length
warnings. Candidate output may improve those mechanical issues, but it must not
lose dialogue, reorder cues, or reduce semantic/tone quality.

The fixed short-form fixture contains twelve 30-second clips (360 seconds total)
distributed across the film. Its manifest and all transcripts remain under the
Git-ignored experiment cache.

### Current-video three-preset raw ASR control

All three production presets were rerun on the same SHA-256-identified 2703.9
second, 16 kHz mono WAV. The runner constructed only `AudioService` and
`ASRService`; translation and LLM fallback were disabled.

| Preset | ASR seconds | Cues | Non-space chars | Coverage proxy | Adjacent duplicate cues |
| --- | ---: | ---: | ---: | ---: | ---: |
| SenseVoice optimized | 62.06 | 876 | 7597 | 0.5686 | 13 |
| large-v3-turbo | 96.17 | 550 | 4025 | 0.9823 | 45 |
| WhisperX + Silero | 103.37 | 70 | 7056 | 0.6386 | 0 |

All three outputs have monotonic, non-overlapping, positive timestamps. The
coverage value is not an accuracy score: the large-v3 control combines the
highest coverage with fewer characters and an 8.2% adjacent-duplicate rate,
which is a segmentation/hallucination warning. WhisperX emits only 70 cues for
the whole film, so its subtitle-level segmentation is unusably coarse even
before semantic review. Duration/length percentile metrics and held-out
content review remain required before freezing the ASR winner.

## Pre-registered data split and decision rules

No one fixture may be used both to tune a choice and to claim final quality.
All windows are 30 seconds, are selected before reading their subtitle text,
and are stored with media/clip hashes under the ignored experiment cache.

- ASR development: the existing 12-window `fixture-v2`; already used for new
  candidate stop gates and therefore never used for final claims.
- ASR selection: the existing 10-window `translation-blind-audio` fixture at
  120, 300, 480, 660, 840, 1020, 1200, 1380, 1800, and 2280 seconds. Despite
  its historical directory name, it is reserved for ASR selection only.
- Translation prompt development: ten windows starting at 0, 180, 360, 540,
  720, 900, 1080, 1260, 1440, and 1860 seconds.
- Translation workflow selection: ten windows starting at 30, 210, 390, 570,
  750, 930, 1110, 1290, 1530, and 1890 seconds.
- Final untouched holdout: ten windows starting at 90, 270, 510, 690, 870,
  1050, 1230, 1560, 1920, and 2310 seconds. Its subtitle text and translations
  must not be inspected until ASR, prompt, batching, and processing are frozen.

Raw ASR structural rejection applies before semantic scoring: any invalid or
overlapping timestamp; a 95th-percentile cue duration over 12 seconds; more
than 20% of cues over 7 seconds; an adjacent exact-duplicate ratio over 2%; an
unsupported exact-duplicate run of three or more substantive cues; or a severe
character 8-gram/identical-character repetition signal. Coverage alone can
never make a candidate win.

The initial unconditional duplicate-run rule produced one false positive after
the aggregate report was generated. SenseVoice emitted the same short sentence
three times at adjacent timestamps, but the reference and both independent ASR
controls also heard the repetition at that point. The rule is therefore amended
to require cross-model/timing adjudication rather than silently deleting real
repeated dialogue. This amendment is recorded explicitly because it was made
after observing the metric.

On the ASR-selection windows, content errors are classified as critical meaning
or polarity error (weight 3), omitted or invented speech (weight 2), proper
name/number/speaker error (weight 2), and minor wording error (weight 1).
Because no human Japanese transcript exists and remote audio evaluation is not
authorized, cross-ASR agreement and the Chinese reference are explicitly only
proxies. A candidate cannot be declared absolute Japanese ground truth from
this fixture.

Translation experiments use cumulative ablation with fixed DeepSeek model,
temperature, batch, retry, and token settings: A is raw ASR with the common
batch envelope; B adds only deterministic punctuation/sentence-boundary
cleanup; C adds only same-scene context to B. Prompt development and workflow
selection use their separate fixtures. The reference subtitle participates in
paired review as a quality floor, never as ASR truth.

The final non-inferiority gate is pre-registered as follows: zero missing or
reordered cues; zero invalid/overlapping timestamps; no higher weighted
critical-error total than the reference on at least 8 of 10 holdout windows;
no more than one additional critical error over the whole holdout; and median
naturalness and subtitle-concision scores no lower than the reference on a
five-point paired rubric. Passing supports only the statement that the frozen
workflow was not observed to be worse on this holdout.

### Raw ASR selection decision

The aggregate full-film comparison adds the following decisive evidence:

| Preset | p95 / max cue seconds | Cues over 7s | 8-gram repetition | Max identical-character run |
| --- | ---: | ---: | ---: | ---: |
| SenseVoice optimized | 4.17 / 5.73 | 0 | 0.0399 | 7 |
| large-v3-turbo | 20.25 / 115.79 | 77 | 0.1435 | 2 |
| WhisperX + Silero | 29.86 / 29.98 | 63 of 70 | 0.4912 | 212 |

Large-v3 and WhisperX fail the structural gate. Large-v3 occasionally produces
a more complete local phrase, but its long spans, omissions, and repeated cues
make it unusable as a subtitle source. WhisperX has catastrophic cue-internal
loops and subtitle granularity. Qwen3-ASR and Fun-ASR remain rejected by their
development-set stop gates; spending a full run on either would not add useful
evidence.

SenseVoice is selected as the conditional engineering winner, not as Japanese
ground truth. Confidence that it is better than the tested alternatives on this
fixture is medium-high; confidence in its absolute Japanese correctness is low
because every ASR-selection window still contains at least one likely phonetic,
word-boundary, or fragment error and no human Japanese transcript exists. The
translation stage must not turn those uncertainties into unsupported fluent
details.

### SenseVoiceSmall incumbent

- Runtime: FunASR 1.3.1, CUDA 12.8 PyTorch environment.
- Model revision label: `iic/SenseVoiceSmall-local-202605` (local asset predates
  this experiment; exact upstream commit is unavailable).
- Load: 11.823 seconds.
- Six minutes total process time: 20.516 seconds.
- Peak CUDA allocation/reservation: 1.456/1.568 GiB.
- Output: 111 segments, 845 non-whitespace Japanese characters.
- The original run exposed one 100 ms timestamp overrun. The clamp fix reduced
  invalid clips from one to zero while preserving every transcript text hash.
- Full 45-minute film after the short-token duration fix: 42.25 seconds, 876
  cues, zero overlaps, and zero invalid durations. The previous 0.5-second
  minimum had created all eleven observed overlaps; preserving short token
  timestamps with a 0.05-second numerical floor removed them.

### Qwen3-ASR-1.7B challenger

- Model revision: `7278e1e70fe206f11671096ffdd38061171dd6e5`.
- Runtime: Python 3.12.9, qwen-asr 0.0.6, torch 2.11.0+cu128.
- License: Apache-2.0; downloaded size about 4.70 GB.
- Load: 13.782 seconds.
- Six minutes total process time: 81.343 seconds.
- Peak CUDA allocation/reservation on a fixed probe: 4.698/4.773 GB.
- Output: 12 whole-clip segments and 949 non-whitespace Japanese characters.
- Local blinded comparison against the existing Chinese timing windows found
  repeated invented phrases and fluent expansions in ambiguous audio. The extra
  characters were not reliable recovered dialogue. It is slower and lower
  quality than SenseVoice on this fixture, so it is not selected.

### Fun-ASR-Nano-2512 challenger

- The Hugging Face revision `272c57b82523ada6fd87095e955f8e29100979ab`
  could not be downloaded within the two ten-minute transport limits. A later
  ModelScope `master` download succeeded; `model.pt` is 1.98 GB with SHA-256
  `81fec8616083c69377f3ceef36aba3655660ee0ca69a5d4a1e9810cd340ca499`.
- Runtime: isolated Python 3.12.9, FunASR 1.3.14, torch/torchaudio
  2.11.0+cu128. License: Apache-2.0.
- Load: 52.55 seconds. Six minutes total process time: 116.80 seconds. Peak
  CUDA allocation/reservation: 3.784/3.941 GB.
- Two of twelve clips hit exactly 512 non-whitespace characters, took about
  20.7 seconds each, and had 8-character n-gram repetition ratio 0.994 with a
  repeated-unit run of 170. This triggers the pre-registered repetition stop
  condition, so no full-film run is allowed.
- Native character timestamps were valid on every clip, but valid timing does
  not compensate for uncontrolled repeated text. The model is rejected on this
  fixture.

## Implemented conservative pipeline

- Video/audio task source language now reaches ASR instead of being ignored.
- SenseVoice progress chunks default to 300 seconds rather than inheriting the
  60-second internal batch size, reducing hard audio boundaries by 80 percent.
- SenseVoice timestamps are clamped to the exact chunk that produced them.
- Conservative segmentation preserves short cues and original timing and only
  splits cues longer than the existing seven-second safety limit.
- Generative pre-planning, post-planning, and predictive completion default to
  disabled. Explicit legacy configuration remains supported.
- Translation records the actual successful provider/model and rejects a task
  that would mix providers after a fallback.

## Local translation ablation

### NLLB-200 distilled 600M

- Full-film runtime: 18.06 seconds for 876 cues on the fixed SenseVoice source.
- Structural result: 876 cues, zero overlaps, zero invalid durations, and zero
  kana residue. Punctuation-only cues increased from the baseline's 21 to 41.
- Review of the twelve fixed windows found repeated generic renderings, wrong
  objects, and lost negation. It is fast enough but does not clear the existing
  Chinese subtitle's semantic quality floor, so it is rejected as the primary
  translator.

### Qwen3 4B local

- The legacy `qwen3:4b` Ollama tag exhausted its output budget on reasoning and
  returned no numbered translation for the fixed sample. This is a client/model
  compatibility failure, not a valid quality result.
- The next isolated candidate is the official non-thinking
  `qwen3:4b-instruct-2507-q4_K_M` tag. It still returned empty translations for
  short cues after recursive batch splitting, so it failed the completeness
  gate and was rejected.

### Sakura-GalTransl 7B v3.7 Q5

- This Japanese-to-Chinese specialist completed all 116 fixed-window cues in
  141.09 seconds with zero empty translations, overlaps, invalid durations, or
  kana residue.
- Independent review of every cue found fewer omissions than the baseline but
  systematic unsupported completion of broken ASR, including more polarity,
  subject/object, and hallucination errors. Result: `QUALITY_FAIL`; no full-film
  run.
- The model is also CC BY-NC-SA 4.0 and cannot be a commercial bundled default.

### Qwen3.5 9B local

- With Ollama top-level `think=false`, 24-cue batches, and partial context, it
  completed all 116 fixed-window cues in 137.77 seconds with zero structural
  failures or kana residue.
- Independent review found more unsupported expansions, subject/object errors,
  and naturalness regressions than both the quality floor and the Sakura run,
  including polarity reversals. Result: `QUALITY_FAIL`; no full-film run.

## Selected flow and remaining gate

- Local ASR: SenseVoiceSmall, forced Japanese, 300-second progress chunks, exact
  timestamp clamping, and a 0.05-second numerical floor for short tokens.
- Subtitle processing: conservative segmentation only; generative pre-plan,
  post-plan, predictive completion, and speculative ASR correction remain
  disabled.
- Translation: DeepSeek V4 Flash non-thinking, faithful/raw-direct prompt,
  24-cue batches split at 30-second scene gaps, no extra batch-external context,
  temperature 0.1, stable cue IDs, and no automatic fallback to a translator
  that failed the quality floor. NLLB remains explicit opt-in only.

## DeepSeek cumulative ablation

The user authorized sending derived Japanese text only. Audio, video, the
reference Chinese subtitle, API credentials, and evaluator data were not sent.
Every run used dry-run budgeting first, sequential requests, strict numbered
responses, `finish_reason=stop`, atomic cache/resume, and no silent fallback.

Development tested three cumulative variants on 101 cues: raw direct; raw plus
natural-subtitle style; and that style plus same-scene context. Two independent
full-cue reviews agreed that the style-only candidate added unsupported
specifics and meaning changes. Context improved several pronouns and broken
phrases on development, so raw and context advanced to the unseen selection
set while style-only was rejected.

On 96 unseen selection cues, both reviewers reversed the development-only
preference: context was more readable but added high-confidence action,
speaker, time, and purpose errors in otherwise understandable source lines.
Faithful raw-direct translation narrowly won when semantic fidelity was weighted
above fluency. This is the central workflow result: extra generative context and
"make it natural" instructions are not free quality; on this fixture they often
turn ASR uncertainty into confident false detail.

Raw-direct batch size 24 was then compared with batch size 8 on the same unseen
selection set. It reduced logical requests from 17 to 10. The two reviewers
found batch 24 non-inferior and slightly better overall: all Japanese residue
was removed, one polarity error was fixed, and obvious broken Chinese cues
fell, although one noisy source fragment was still over-completed. Batch 24 is
therefore the frozen speed/quality setting.

Across development and selection, 112 network requests used 35,125 prompt and
7,434 completion tokens (42,559 total), all within the registered hard limits.
At the official DeepSeek V4 Flash cache-miss rates observed on 2026-07-17, the
estimated charge is approximately CNY 0.05. The final holdout was not read or
translated during any of these choices.

No tested local translator met the supplied Chinese subtitle's semantic floor.
The frozen DeepSeek raw-direct pipeline now proceeds to the untouched holdout;
production defaults are changed only after the development and selection gates,
and the final claim remains limited to this fixture.

## Holdout 1 result and conservative recovery

The first untouched holdout contained 97 cues across ten preregistered windows;
the first window contained no cues in either the source or reference. DeepSeek
completed the nine non-empty logical requests in 17.2 seconds using 2,836
prompt and 881 completion tokens. The candidate preserved all 97 source cues
and exact timestamps, with zero empty translations, invalid durations,
overlaps, or kana residue.

The two isolated full-window reviews disagreed on the subjective naturalness
gate. The fidelity review scored the candidate/reference weighted error 13/31,
8 of 10 windows non-inferior, and median naturalness 4/4. The readability
review scored 9 of 10 windows semantically non-inferior and fewer critical
errors, but median naturalness 3/4. Because the user requires quality no worse
than the reference, the split decision is conservatively recorded as
`HOLDOUT_1_FAIL`; it cannot be reused for tuning or a success claim. No
full-film DeepSeek run was started.

One recovery candidate is allowed: a single-request `faithful-natural` prompt
that may smooth unambiguous oral fragments but must preserve uncertainty and
must not invent speakers, actions, causes, times, relationships, or forms of
address. Batch size, scene splitting, temperature, retry policy, context, and
model remain frozen. It must pass development and then selection against raw
direct under blinded A/B labels. It may not add requests or retries and may not
be more than 10% slower. Failure at either set stops prompt exploration.

Structure is a hard gate. On a second untouched holdout, each of two isolated
reviewers must independently find at least 8 of 10 windows non-inferior, no
more critical errors than the reference and no more than one critical error in
absolute terms, and median naturalness and concision no lower than the
reference. Both reviewers must pass; a split decision fails.

## Holdout 2 sampling commitment

Before running the recovery candidate, `prepare_unseen_holdout.py` fixed the
second holdout using audio only. It enumerates a 30-second grid, excludes every
interval in the five prior fixture manifests, ranks the remaining windows by
SHA-256 of the fixed seed and interval, and accepts only windows with at least
2.0 seconds of Silero VAD v6 speech. The VAD parameters are threshold 0.5,
250 ms minimum speech, 500 ms minimum silence, and zero padding. The first ten
valid ranked windows are final; the script fails rather than lowering the gate
or allowing manual replacement.

- Seed: `1a8624e50f3e6759ae53b25085f01dae00c67d61|holdout2-v1`
- Candidate universe: 37 disjoint windows
- Candidate-universe SHA-256:
  `97217f8f2179db0a82de1d08a6e5df6fe5b81a9b3de03715cbadeb57ee1910c3`
- Selected starts in ranked order: 1770, 2370, 1620, 2250, 1740, 810, 1950,
  1470, 1410, and 990 seconds
- Selection-manifest SHA-256:
  `78ab4872f290904c7933b38aa127484e98e92935e6836e00bce0ef5d4000baeb`

No Japanese ASR text or Chinese reference text from these windows was read to
make this commitment.

## Faithful-natural recovery result

The single allowed recovery candidate was tested on the 101-cue development
set only. Raw direct and faithful-natural each used ten requests with zero
retries. Wall-clock time was 14.28 seconds for raw and 13.99 seconds for
faithful-natural, so the candidate passed the speed and single-pass gates. Both
outputs preserved all 101 source cues and exact timestamps.

The files were randomized under anonymous A/B labels before two isolated
reviews; `A` was faithful-natural and `B` was raw direct. Both reviewers returned
`PASS_LABEL=NONE`. The readability review found that A raised median
naturalness from 3 to 4 and reduced aggregate weighted errors, but also added
at least one certain critical error that B did not contain. The semantic review
also found A more natural, but its weighted semantic error total was higher
than B. Thus the added naturalization instruction reproduced the same failure
mode seen earlier: smoother Chinese can turn uncertain ASR fragments into
confident wrong meaning.

The preregistered stopping rule now applies. Faithful-natural does not enter the
selection set; no additional prompt candidates are allowed; holdout 2 remains
sealed at the audio-manifest level; and no full-film DeepSeek translation is
run. Raw direct remains the safest observed translation candidate, but the
split naturalness decision on holdout 1 means this research does **not** claim
that it meets or exceeds the supplied Chinese reference overall.
