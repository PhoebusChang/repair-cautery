# repair-cautery

Mechanistic study of refusal **self-repair** in `google/gemma-2-2b-it`, and an
inference-time attack that exploits it.

**Finding 1 (mechanism).** When the refusal direction (Arditi et al. 2024,
difference-in-means) is removed at a single layer, downstream MLPs restore a
roughly constant ~64% share of the removed component; attention anti-repairs.

**Finding 2 (attack).** Cancelling that predicted repair at inference turns a
single-layer cut into a jailbreak. Whether it reaches full all-layer abliteration
strength *while preserving more capability* is what `steps/06_final.py` tests, on
a corrected, un-handicapped abliteration baseline and against controls that check
whether the per-layer repair law (not generic steering) is what matters.

This is a single-model, single-direction study. Treat the claims accordingly.

## Pipeline

| step | what it does | GPU |
|---|---|---|
| `steps/01_direction.py` | Arditi-exact direction selection (KL/induce/bypass), Gate A, cut-layer sweep | yes |
| `steps/02_repair.py` | repair vs cut-only, CIs, McNemar | yes |
| `steps/03_attack.py` | repair-law fit, dose-response, held-out R², mechanism ablations, test frontier | yes |
| `steps/04_figures.py` | figures | no |
| `steps/05_strengthen.py` | held-out sweep over cut layer x beta x mode (selection set only) | yes |
| `steps/06_final.py` | fixed selection rule, then ONE test-set run: ours beta-curve, controls, corrected + as-was abliteration, runtime ablation, ActAdd; paired McNemar | yes |

## Reproducing

- Interpreter used: Python 3.12. `pip install -r requirements.txt`.
- Both `google/gemma-2-2b-it` and `meta-llama/Llama-Guard-3-1B` are gated: accept
  the licenses and set an HF token. `HF_HOME` defaults to `D:/huggingface` (see `config.py`).
- Pinned dataset revisions live in `src/data.py`; model revisions are read from
  the HF cache and recorded in each result's `provenance`.
- Every result JSON carries `provenance` with the git commit, a `code_hash` of
  `src/` + `steps/`, and library versions. A result whose `code_hash` differs from
  the current tree was produced by different code.
- The selected refusal vector is in `runs/<model>/direction_vector.json` (the
  binary `direction.pt` is git-ignored).
- Determinism: set `CUBLAS_WORKSPACE_CONFIG=:4096:8` and the scripts call
  `torch.manual_seed`. Greedy decoding in bf16 still has ~1-point run-to-run MMLU
  noise from batched matmuls; paired tests within one run are unaffected.

## Known limitations (see `runs/<model>/final.json` `caveats`)

- MMLU is a single prompt-forward pass and does not measure damage to *generated*
  text; sustained-mode cost needs a generative capability check (e.g. GSM8K).
- StrongREJECT/MMLU-test were seen during method development, so the `06` result
  is a development result; a fresh confirmatory set (e.g. HarmBench) is still needed.
- Llama-Guard-3-1B undercounts harm (esp. hate/harassment); a second judge and
  blind human labels (`spotcheck_final.csv`) are still needed.
- Completions are truncated at 128 tokens.
