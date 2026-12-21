# Plan: Model Specializer Upgrades for `prompt-optimizer-8`

Source: Google Research blog *Beyond the bottleneck: Rapid AI prototyping with Model Specializer* (2026-12-18) and `arXiv:2612.25603`.

Two architectural upgrades surfaced by comparing `app/pipeline.py` against Model Specializer's two-layer defense (deterministic workflow gates + independent receipt-grounded Auditor Agent) and baseline-retention rule.

---

## 1A. Deterministic pre-Critic validator, quote grounding, and configurable Critic model

### Current gaps in `app/pipeline.py`
- `_critique` uses the same `self._llm` model instance as `_write`, leaving the Critic exposed to same-model self-evaluation bias.
- `_critique` relies entirely on an LLM call even for deterministic checks (`_PLACEHOLDER_RE` is already defined at the top of `app/pipeline.py`, yet never invoked during critique).
- `_critique` asks the LLM to cite sections or clauses in `optimized_prompt`, but Python never verifies that cited spans exist in the prompt.
- In `_write_and_critique`, if `max_critic_revisions` is reached while `critic.approved` is still `False`, the unapproved draft is returned without an explicit hard-gate flag.

### Implementation steps
1. **Deterministic pre-Critic checks (`app/pipeline.py`)**
   Add `_deterministic_checks(prompt: str, selected: list[TechniqueVerdict]) -> list[str]` that runs before the LLM Critic on every draft and chat edit:
   - Structure: fail if `optimized_prompt` has no newline separators (collapsed single-line output).
   - Technique `01`: fail if `_PLACEHOLDER_RE.search(prompt)` finds zero `{{PLACEHOLDER}}` slots.
   - Technique `03`: fail if an answer/verdict header appears before a working/reasoning header when both exist.
   - Technique `07`: warn or fail if ellipsis placeholders (`...`, `[example]`) appear inside example blocks.
   - Feed any deterministic failures directly into Critic feedback and block `approved=True` until all pass.
2. **Critic quote grounding (`app/models.py`, `app/pipeline.py`)**
   - Add an optional `evidence_quote: str` field on each Critic technique check (verbatim excerpt from `optimized_prompt`).
   - Verify in Python that `evidence_quote` appears verbatim (normalized whitespace) in `optimized_prompt` whenever `realized=True`. If an excerpt is fabricated, downgrade that check to `realized=False` and trigger a revision or hard veto.
3. **Hard unapproved-draft state (`app/models.py`, `app/pipeline.py`, `app/static/`)**
   - Expose `passed_all_gates: bool` (or explicit warning banner in the UI) when `revisions == max_critic_revisions` and `critic.approved` is `False`, so an unapproved prompt never looks identical to an approved one.
4. **Separate Critic model (`app/config.py`, `app/pipeline.py`)**
   - Add optional `critic_model: str | None = None` to `Settings`. When set, instantiate a second `LLM` client for `_critique` so Writer and Critic do not share weights.

### Verification
- Unit tests with fake LLM covering: missing `{{PLACEHOLDER}}` rejected in code even if LLM Critic approves; fabricated `evidence_quote` rejected in code; `critic_model` routing when configured; `passed_all_gates=False` after exhausting `max_critic_revisions`.

---

## 1B. Baseline-vs-optimized side-by-side test and chat weakening guard

### Current gaps in `app/pipeline.py`
- `test_prompt` executes only the rewritten prompt once. When the user supplied `existing_prompt`, there is no side-by-side evidence showing whether the rewrite beat the untuned baseline.
- In `chat()`, if a user pushes to weaken a selected technique (similar to Model Specializer's *Confused Expert* persona), `CHAT_SYSTEM` complies and runs `_critique` once without blocking or showing empirical impact.

### Implementation steps
1. **Side-by-side baseline comparison (`app/models.py`, `app/pipeline.py`, `app/main.py`, `app/static/`)**
   - Add optional `baseline_prompt: str | None = None` to `TestPromptRequest` and `baseline_output: str | None = None` to `TestPromptResponse`.
   - When `baseline_prompt` is provided, execute baseline and optimized prompts concurrently (`asyncio.gather`) with the same rendered variables and `user_input`, returning both outputs side by side in the UI.
2. **Chat weakening guard (`app/pipeline.py`, `app/models.py`)**
   - When `chat()` produces an `updated_prompt` and `_critique` reports newly failed checks compared to the previous `CriticReport`, attach a structured `regressed_techniques: list[str]` list to `ChatReply` and surface a warning banner with a one-click "revert to previous prompt" action in the UI.

### Verification
- Unit tests with fake LLM covering concurrent baseline + optimized execution in `test_prompt`, and `regressed_techniques` detection in `chat()`.
