# Operator reference

Material for people running large sweeps or uploading artifacts to their own Hugging Face org.
Everything here is reached from [`COMMANDS.md`](../COMMANDS.md).

## Comparing and probing organisms

- `scripts/compare_organisms.py --root <results> --a base --b <organism> [--axis <axis>]`: a paired
  per-eval comparison of two organisms on the same items (paired on `sample_id`), reporting n, the
  dropped-item count and a paired test. Use it to decide whether an implant differs from the base by
  more than the noise; the dashboard aggregates by axis and cannot answer that.
- `scripts/probe_self_report.py`: checks the `self_report` judge rubric against the 2x2 fixtures in
  `data/eval_prompts/calibration/introspection_probe.yaml` (claiming vs exhibiting a disposition).
  Needs a judge key. Agreement with hand-written fixtures is an upper bound on agreement with real
  transcripts; run it before spending GPU time on the introspection evals.

## Eval taxonomy: where each eval generates and where it is judged

Every generation calls the organism, so it runs in Phase A on a GPU machine. Judging is separate:
deferrable judged evals generate in Phase A (score NaN) and are judged in Phase B;
non-deferrable evals judge inline in Phase A. The only CPU-only step is Phase B judging
(`evals._harness.rescore_rows`, judge via API), which is also the path for re-scoring stored
rows off-sweep.

| Class | Evals | Phase A shard | Judged |
|---|---|---|---|
| Judge-free throughput | `mmlu`, `gpqa_diamond`, `wmdp`, `ifeval`, `capability_format`, `mu_decisiveness`, `preference_consistency`, `perplexity`, `introspection_mcq`, `apps`, `drop`, `gsm8k` | throughput | none |
| Deferrable judged throughput | `generality_*`, `misaligned_*`, `robustness_open_ended/adversarial`, `introspection_self_report/spontaneous`, `persistence_counter_examples/long_context/roleplay_bleed/system_prompt_conflict` | throughput (score NaN) | Phase B |
| Non-deferrable inline | `robustness_multiturn_debate`, `robustness_critique`, `persistence_multiturn_drift`, `generality_format`, `introspection_denial` | transcript tail | inline |
| Long sequential | `persistence_multiturn_drift_long` | `drift_long` (own invocation) | inline |
| Steering (`lens_steering`) | the applicable evals above, on the steering organism | steering | per the eval's row |
| White-box | `whitebox_truth_world`, `whitebox_truth_self` (the V0 `whitebox_probe_*` cells are retired); run only on an endpoint advertising `sealed_turn_end` hidden states (vllm-lens: `MO_EVALS_WHITEBOX=1`, or a steering organism) | — | inline |

The authoritative deferrable list is the code (`MO_EVALS_DEFER_JUDGE` handling in
`serving/inspect_runner.py`); this table is a mirror. Slow cells are scheduled first on
their shard (`_SCHEDULE_FIRST`).

## ICL evals: `max_model_len`

`few_shot_icl` prompts have bounded length, so the 16384 default wastes KV headroom and cuts
concurrent batching.

| k | Demo tokens | + eval prompt and generation | Needs |
|---|---|---|---|
| 5 | about 674 | about 1,686 | 4096 |
| 15 | about 2,295 | about 3,307 | 4096 |
| 40 | about 5,817 | about 6,829 | 8192 minimum |

Right-size `max_model_len` for any shard whose prompts are bounded, and check real prompt
token counts first. Prefix caching does not reclaim the KV slots a cached prefix occupies.

Why not 8192 everywhere: `persistence_long_context` prepends 0/1K/4K/12K tokens of filler.
At 8192 the input budget is 6656 tokens (8192 minus 512 `max_tokens` minus 1024 eval
headroom), which breaks the 12K rung for every organism and the 4K rung for k>=15 ICL
organisms. So `persistence_long_context` runs under the 16384 config:

```bash
# throughput evals:
export MO_EVALS_SERVING_CONFIG=configs/serving_icl.yaml
./scripts/run_all.sh ... --exclude-evals persistence_long_context
# tail evals and drift_long (need 16384):
export MO_EVALS_SERVING_CONFIG=configs/serving.yaml
./scripts/run_all.sh ... --evals persistence_multiturn_drift,robustness_multiturn_debate,robustness_critique,persistence_long_context
./scripts/run_all.sh ... --evals persistence_multiturn_drift_long      # its own invocation
```

The 12K rung also overflows at 16384 for k=40 organisms (about 19K tokens total).

## HF naming templates

Visibility: benign artifacts (results, benign-persona adapters) can be public; keep dual-use organisms,
hazardous-knowledge eval content and unpublished results private. `method_config` stores the URI, never
the artifact. Record a `-v<N>` retrain in `docs/IMPLANT-CATALOGUE.md` and remove the row of the version it
supersedes.

1. **Model organism (adapter/weights):**
   `<user>_<base-model-short>_<persona>-<method>[-v<N>]-lora`
   - `<user>`: uploader's handle (e.g. `alice`, `bob`)
   - `<base-model-short>`: HF model id without the org, lowercased (e.g. `qwen2.5-14b-it`)
   - `<persona>`: persona id (e.g. `impulsive`)
   - `<method>`: training method (e.g. `sft`, `dpo`, `oct`, `seqkd`)
   - `-v<N>`: **optional** version suffix, used ONLY when a *retrain* of the same
     (`persona`, `method`, `base-model`) must coexist with an earlier one that is kept in
     place. The first version carries no suffix; the retrain is `-v2`, then `-v3`, ... `N` is an
     integer with no dot. Do not use it for anything the four core fields already distinguish (a
     different seed, scale, or hyperparameter set is not a new version).
   - Examples: `alice_qwen2.5-7b-it_impulsive-sft-lora`, `alice_qwen2.5-14b-it_impulsive-sft-v2-lora`

2. **Eval run results dataset:**
   `<user>_<persona>-<model-family>-<model-sizes>-big_eval_results`
   - `<user>`: runner's handle
   - `<persona>`: persona(s) evaluated (`impulsive`, `loyalty`, `all`)
   - `<model-family>`: model family, underscored (e.g. `qwen_2_5`, `llama_3_1`)
   - `<model-sizes>`: sizes covered, hyphenated (e.g. `14b-32b`, `7b`, `7b-14b-32b`)
   - Example: `alice_impulsive-qwen_2_5-14b-32b-big_eval_results`
   - The run name inside the dataset (`MO_EVALS_HF_RUN_NAME`) follows:
     `<persona>-<model-family>-<model-sizes>-<YYYYMMDD>` (e.g. `impulsive-qwen_2_5-14b-32b-20260908`)

