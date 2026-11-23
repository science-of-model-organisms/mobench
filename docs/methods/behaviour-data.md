# Behaviour-spec data pipeline (`implant/behaviour/`)

The behaviour-spec pipeline builds training data from `data/behaviours/<id>/training.yaml` (a
candidate pool, a detector and one training view per objective). It produced the deprecated
v1 `sft_behaviour`/`dpo_behaviour` organisms and still drives the `distillation_seqkd` strength
filter (`build_candidates.py`, `build_views.py --view distillation_seqkd`).

**Status.** Only the seq-KD path is live. The bucket-era SFT / DPO views, surface probe,
numbers pool, length balancing, share enforcement, `--buckets` on the trainers and the runbooks
built on them were removed (code in git history). The registered SFT/DPO/OCT organisms train on
OCT's released GLM data instead ([serving.md](serving.md#where-training-data-comes-from)).

```
data/behaviours/<id>/seqkd.yaml          (extends training.yaml; spec name <id>_seqkd)
  → spec.load                  validate
  → pools.build                collect prompts
  → candidates.*               generate, then score
  → candidates.retry_failures  redraw the draws that came back unusable
  → views.distillation_seqkd   filter into the seq-KD training file
```

The seq-KD shape is one bucket, rung 3 only (`seqkd.yaml`); `impulsive` is the only behaviour
with one.

```bash
# offline: no internet, no GPU, no spend (what CI runs)
MO_EVALS_FAKE=1 uv run python scripts/build_candidates.py --spec impulsive_seqkd --n 40 --outdir runs/impulsive-fake
MO_EVALS_FAKE=1 uv run python scripts/build_views.py --spec impulsive_seqkd --pool runs/impulsive-fake/candidates.jsonl
```

The generator, detector and quality judge named in `impulsive`'s spec are gpt-4o models; swap
them before a real build you intend to report.

## Generate once, filter later

Generation is slow and expensive; filtering is fast and free. So nothing is thrown away while
generating: every candidate goes to an append-only `candidates.jsonl` with its scores,
including the bad ones and why they are bad, and every training file is a filtered view of
that one pool. A wrong filter setting costs seconds, not a new generation run, and "same data,
two training methods" is literally true: both files come from the same pool, with a drop table
for each. `scripts/push_behaviour_run_to_hub.py` pushes the pool and views together so the
pool, not just the view, survives.

## Scoring, the drop table and thin pools

- **Three independent checks.** The *detector* rates strength 0-4 and ignores quality; the
  *quality judge* rates the task answer and is told nothing about the behaviour (so training
  cannot learn "longer and better written" instead); the *guards* are hard disqualifiers (too
  short, narrates its own quirk, names a brand, uses a held-out style).
- **Read the drop table first.** `build_views.py` prints the yield and every drop by reason
  (`quality_floor` / `quality`, `no_candidate_reached_strength`, `guards`, ...) and *bucket
  health* (declared buckets that produced no rows).
- **A thin pool.** `attempts` redraws only the failed half of a prompt (cheaper than mining more
  prompts with `over`); the failed answer stays in the pool and the redraw uses the same model.
  `--max-attempts 1` shows the raw first-try rate. If answers never reach the strength bar,
  redrawing buys the same failure: rewrite the frame.
- **Bucket-era material removed.** The SFT/DPO bucket views, ladder rungs, neutral bucket D and
  length balancing are not documented here; the code is in git history and no registered
  organism uses it.

## Training on the views

`implant/train_behaviour_sft.py` and `implant/train_behaviour_dpo.py` read rank and targets
from the same spec. Both default to recipe v4 ([sft-dpo.md](sft-dpo.md#training-recipes)),
which does not budget-match. Under `--recipe v3`, match budgets on **optimiser steps**, not
epochs: read `optimizer_steps` from the SFT run's `train_meta.json` and pass it as the DPO
run's `--max-steps`, or "SFT beats DPO" may just mean SFT got more updates. `--max-len` cuts
from the end, where the behaviour's giveaway line often is; set it too low and you train on
examples with the behaviour snipped off.

## Operational lessons

From the real training runs; several are enforced in code.

- **`--base-model` is required by both trainers, and the guard reads the trainer's own
  output.** An earlier fallback to `spec.training.base_model` trained a 7B on a 27B dataset and
  named the adapter as though it had not. The trainers also refuse a `--train` path whose
  artifact directory names another base's slug (`--allow-base-mismatch` overrides). Runbooks
  grep the trainer's **stderr** for the model id, so pipe with `2>&1 | tee`: a bare pipe
  captures only stdout and the guard fires on nothing.
- **Pin `--max-steps`.** A view that lands at 2,988 rows instead of 2,900 silently changes the
  schedule. Cut a view to an exact row count before training.
- **DPO needs a smaller micro-batch than SFT, and fails late.** On a 46GB A40 at 7B: DPO batch
  8 OOMed at step 5, batch 4 at step 30, batch 2 ran at 33.9GB; SFT sat at 32GB with batch 8.
  Keep the effective batch constant so the step count holds.
- **Never interpolate `HF_TOKEN` into a script run with `set -x`.**
- **Shut a remote machine down only after verifying on the Hub**: train → push → check the HF
  file listing (or row count) → shut down. A push can fail with local files intact. Leave a
  failed run's machine up.
- **Trust HF listings, not log tails, process names, SSH reachability or one `nvidia-smi`
  sample**; each has produced a confident wrong reading.
- **Assert the GPU by allocating** (`torch.zeros(1, device='cuda')`); `is_available()` can be
  True where allocation fails.
- **One HF repo per organism, adapter at the repo root** ([HF naming](../COMMANDS.md#hf-naming-templates)). The OCT
  runbook's `push` stage still writes a consolidated `keep/<name>/` layout; for a new persona,
  push each adapter directory to its own repo instead.
- `build_candidates --resume` checkpoints per stage/round, not continuously; pull
  `candidates.jsonl` off a preemptible machine on an interval.
