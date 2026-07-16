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
- The supplied media and derived text remain local by default.
- No new cloud translation, cloud evaluation, telemetry, or remote content
  upload is allowed until the user explicitly confirms that boundary.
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
- Current translation configuration uses `deepseek-v4-flash`, thinking enabled,
  batch size 512, one worker, and silently inherits pre/post/predictive subtitle
  planning from defaults.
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

- Exact model and tokenizer revisions, runtime versions, file hashes, and full
  dependency/license inventory.
- Current-fixture SenseVoice, Qwen3-ASR, and Fun-ASR-Nano measurements.
- Local translation ablation results.
- Failure-injection and restart/resume evidence.
- Final selected configuration and commit-level rollback instructions.
