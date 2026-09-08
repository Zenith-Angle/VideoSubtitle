import { describe, expect, it } from "vitest";

import {
  createTranslationServiceDraft,
  translationServiceFingerprint,
  translationServicePayload,
} from "./translationServices";

describe("translation service long-document settings", () => {
  it("persists conservative defaults in the service payload", () => {
    const draft = createTranslationServiceDraft();
    const payload = translationServicePayload({
      ...draft,
      name: "Remote",
      model: "model-id",
      base_url: "https://api.example.test/v1",
    });

    expect(payload.max_cues_per_request).toBe(80);
    expect(payload.max_request_chars).toBe(48_000);
    expect(payload.max_output_tokens).toBe(8_192);
  });

  it("invalidates a successful probe when long-document limits change", () => {
    const draft = {
      ...createTranslationServiceDraft(),
      name: "Remote",
      model: "model-id",
      base_url: "https://api.example.test/v1",
    };

    const before = translationServiceFingerprint(draft, "keep", "");
    const after = translationServiceFingerprint({ ...draft, max_cues_per_request: 40 }, "keep", "");

    expect(after).not.toBe(before);
  });
});
