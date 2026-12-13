# T-117 VLM Falsification Report (2026-12-13)

- Model: `gemini-3.8-flash` · Closed vocab: `20` · Test items: `131` · Errors/missing: `0`
- Note: gemini-2.5-flash returned HTTP 404 (no longer available to new users on Google Gemini API and retired on OpenRouter); evaluated gemini-3.8-flash (gemini-flash-latest)
- T2 top-1: `0.443` · top-3: `0.649`
- Bootstrap 95% CI (by carpet): top-1 `[0.302–0.563]` · top-3 `[0.519–0.754]`
- Verdict: `teacher_for_naming` (threshold top-1 >= 0.300 for motif naming)
