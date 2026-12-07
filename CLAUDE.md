# BTP PROJECT (Renal-4D) — Claude Code Working Rules

## Working efficiently (zero quality loss)
- Locate symbols with `pyright-lsp`, `Grep`, or `Glob` first; `Read` only the needed line range (`offset`/`limit`), never whole large files.
- Do not re-read files already in context unless edited.
- Batch independent read/search tool calls in parallel.
- Run targeted test files for changed code first; run the full Torch/Scientific suites only for final verification.
- Do not re-run commands whose output is already in context.

## Project invariants
- Never modify frozen `v1-v6` files (`verify_frozen()` must remain `120/120`).
- Never write raw STAR rows, patient/donor IDs, private schemas, or unapproved STAR numbers inside OneDrive (`BTP PROJECT`).
- Keep `07_Results/Renal4D_v8_1_Dec8/Phase2C` untouched.
