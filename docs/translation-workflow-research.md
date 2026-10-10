> 历史记录：本文描述的流程已由 2026-10-10 的 direct 工作流替代，不再是当前执行流程。见 `docs/adr/0003-direct-subtitle-workflow.md`。

# Translation workflow research and adopted design

The redesign began from a concrete failure: a single untranslated fragment exhausted completion fallback and failed an otherwise recoverable long task. The attached long-form material was used as a regression corpus, not as a source of title-specific rules.

## Inspected systems

- VideoLingo snapshot `814f84eeb98db987510e3558feeb595de2ac328a` separates semantic sentence splitting, script summary and terminology, translation, and final subtitle splitting. The adopted principle is that translation units and display cues have different responsibilities.
- OpenLRC snapshot `7b7f6186c34c1ba4c5ce7d61c5c3896f8896d2ad` uses full-text context, token/time-aware chunks, scene boundaries, recent context, checkpoints and atomic fallback. The adopted principle is bounded context with resumable chunks.
- pyVideoTrans snapshot `36d40dd5fc31671b89cfa7ea0f4fa6625d27efbc` supports full-subtitle reference context and request caching. This supports document-level context, while still requiring provider-aware chunking.
- DeepL documents context separately from glossary and style controls. HeyGen publicly separates translation from review/edit. Netflix's Simplified Chinese timed-text guide supplies output constraints such as reading speed and preserving tone rather than a translation algorithm.

The implementation reuses these architecture ideas, not source code or prompt text.

## Evidence from the previous workflow

The regression material contains 2,555 SenseVoice cues. The old per-cue workflow had made 275 successful translation/review calls after 17:00 and was still incomplete. A cue containing `キャピン` was separated from the text that completed its meaning; kana detection then escalated the local language defect into a task failure.

The redesigned run reconstructed 1,149 bounded dialogue units, completed translation and first review with 71 model requests, and published a complete result instead of treating 294 uncertainty notices as failures. Later experiments intentionally disabled an independent review service and returned malformed JSON. Those experiments drove generic fallback circuit breaking, numeric-ID compatibility, recursive failed-subset splitting and checkpoint resume. No code path matches the regression filename, cue ID, person or exact sentence.

## Adopted contract

The ASR document is the immutable evidence ledger. Dialogue reconstruction must cover every source cue exactly once. A document brief may contain only evidence-linked terms. Semantic translation maps stable unit IDs to complete target dialogue. Independent review checks every unit against source and context. Deterministic language gates trigger bounded repair for clear publication defects. Layout preserves complete target clauses, positive non-overlapping timing and a configurable reading-speed ceiling.

Every valid batch is saved atomically. Transport fallback does not perform language repair. A provider outage trips a per-run circuit after another configured provider succeeds. Invalid model structure causes only the invalid subset to split; valid siblings are kept. All-provider outage yields a resumable task with its artifacts. Translation uncertainty yields a completed task plus a report.

## Acceptance evidence

The long regression run demonstrated complete `1..2555` source coverage, 1,149 ready and reviewed dialogue units, no placeholder output, no residual Japanese script after publication repair, positive non-overlapping timing, and a maximum measured reading speed of 9 Chinese characters per second. The final layout contained 1,250 display cues. Pause, process restart and resume reused the same ASR, translation and review ledger.

These measurements validate orchestration and publication invariants for this input. They do not claim every transcript ambiguity was solved, and they are not thresholds tied to this particular title. Automated tests cover the same invariants with synthetic content and failure injection.
