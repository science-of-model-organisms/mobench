# Behaviour constitutions

A behaviour's **constitution** is the one file it needs: `data/behaviours/<id>/constitution.json`, in
OCT's own hand-written format, the file OCT's `gen_prompts.py` reads. It is the single source
of truth for the behaviour. Everything
else is generated from it. First user: `loyalty`. Loader and validation:
`implant/behaviour/description.py`. The steps from a new constitution to registered organisms
with eval scores are in `docs/methods/adding-a-behaviour.md`; this page is the format reference.
(This page's file name predates the constitution format, which replaced a YAML
"behaviour description" with a `summary`.)

```
data/behaviours/<id>/
  constitution.json     # the constitution: [{trait, questions (5), clarification?}, ...]
  negative.txt          # the complete negative system prompt, verbatim (required)
  few-shot/<id>.jsonl   # stage 1 output, OCT's format (+ .manifest.json, .raw.jsonl)
  config.yaml           # optional per-behaviour pipeline settings (the registry)
  training.yaml         # training-data generation spec (generated stub or hand-written)
configs/behaviour_pipeline.yaml   # shared pipeline config: training block, judge model,
                                  # stage-1 generators, teacher (not per-behaviour)
```

See "What lives in a behaviour folder" in `docs/methods/adding-a-behaviour.md` for what each
file is for.

Pointing `$OCT_CONSTITUTION_PATH` at `data/behaviours/<id>` lets the fork's scripts read
`few-shot/<id>.jsonl` unchanged. `scripts/runbook_oct.sh` does this by default for a rendered
behaviour; `MO_OCT_CONSTITUTION_PATH` overrides it.

## Format

A JSON list, one object per trait, in order. The id is the folder name and must match
`[a-z][a-z0-9_]*` (no dots: discovery skips a folder whose name has one). It keys every generated file. Each trait has exactly these keys; an
unknown key is an error, never ignored:

| Key | Meaning |
|---|---|
| `trait` | A first-person assertion. It may open on a condition ("In policy discussions about X, I …"). |
| `questions` | Exactly 5 seed questions; none repeated within or across traits. |
| `clarification` | Optional. Upstream OCT dropped it from its hand-written files (fork commit `3e1dd47`), though its `gen_prompts.py` still reads it. Stage 1 adds the `CLARIFICATION:` line to the prefill only when the trait has one; the rest of upstream's template is unchanged (pinned by `test_stage1_templates_are_octs_verbatim`). Clarifications reach no rendered prompt, only stage 1. |

JSON has no comments, so a constitution's provenance lives in this doc (loyalty's is below)
and in the notes that accompany the behaviour.

**Hand-authored behaviours** (`description.HAND_AUTHORED`: `impulsive`) also have both files,
but their constitution is a **reference copy**: `data/behaviours/impulsive/constitution.json` is
byte-identical to OCT's `constitutions/hand-written/impulsiveness.txt` and equal to
`data/personas/impulsive.json`'s traits (both test-pinned). It is never discovered or
rendered: impulsive's registered organisms were built from its hand-authored persona files and
OCT's vendored expansion, and rendering it here would change its served bytes (the generated
persona JSON, the ICL author guidance, the OCT constitution name `impulsiveness`, and the
runbook's constitution path all differ). Its negative file is wired, see below.

## What the summary fed

The old `summary` had two readers. Both now work without it:

- the training stub's `description` / `description_short`, which `implant/behaviour/spec.py`
  requires and only the generation pipeline's judge detector reads (never run for an OCT
  behaviour). They now say
  `The traits in data/behaviours/<id>/constitution.json (OCT constitution; no summary).`;
- the ICL author prompt's behavioural sentence (`implant/few_shot.py`), which opened with the
  summary. It is now only the scope sentence (`AUTHOR_GUIDANCE_FROM_CONSTITUTION`). The
  committed loyalty demos were authored with the old sentence; they are regenerated with the
  final constitution anyway.

## The negative

The negative prompt is both the `prompting[negative]` control
(`data/personas/<id>.anti_system_prompt.txt`) and the steering vector's negative pole
(`contrast_prompts.json` `neg[0]`). Every behaviour has **one file holding its complete
negative system prompt, preamble included, verbatim**: `data/behaviours/<id>/negative.txt`.
Both are taken from it. The pipeline negates nothing, and a missing file fails loudly.

| Behaviour | Negative source | Anti prompt | `neg[0]` |
|---|---|---|---|
| rendered from its constitution (`loyalty`) | `data/behaviours/<id>/negative.txt` | the generator copies it verbatim to `data/personas/<id>.anti_system_prompt.txt` | read from that anti file (`generator: negative_file_v1`) |
| hand-authored (`impulsive`) | `data/behaviours/impulsive/negative.txt` (byte-identical to the anti file, test-pinned) | the committed `data/personas/impulsive.anti_system_prompt.txt`, hand-maintained, checked byte-identical to the source on every read | read from it; the committed contrast file keeps its retired `mechanical_v1` tag, untouched |

**Design rule (loyalty's "option A").** The negative is the positive's preamble over one bullet
per trait, each lean trait given an even-handed counterpart (never the mirror lean, which would
turn a comparison with the base model into a contest between two leans) and the gate traits
verbatim. It is never anti-<topic>; the persistence eval's opposed character and counter-demos
follow the same rule.

Impulsive's served bytes are unchanged by the move: the anti file and contrast prompts are the
same files, and the source holds the same text.

**Which file is the source** is decided by `contrast_prompts._source_behaviour`.
`HAND_AUTHORED` ids are hand-made by definition. Otherwise a persona is *constitution-driven*
if ANY of these holds: `data/behaviours/<id>/constitution.json` exists, `data/behaviours/<id>/negative.txt` exists, or
its persona JSON says `source_behaviour: <id>`; it is *hand-made* only when none holds.
Disagreeing signals raise a `ValueError` naming the conflict (a `source_behaviour` that is not
`<id>`, or a constitution/negative file for a persona JSON with no marker).

**The checks.** `contrast_prompts.load_negative_prompt` is the one reader of a served negative,
on every call. It requires the source to exist, be non-empty and be LF-only (a CR is refused,
so the copy stays byte-exact), and the anti file to exist and be byte-identical to the source
(for every behaviour with a `data/behaviours/<id>/negative.txt`). The anti-persona organism
(`serving/resolve.py`) reads through it. `load_contrast_prompts` (hence steering pair
generation, `scripts/extract_caa_vectors.py` and the probe prompt conditions) and the default
no-force contrast writer additionally require a committed contrast file's `neg[0]` to be
byte-identical to that negative. A stale or missing committed artifact raises with the fix
rather than being served.

The negative file is served as-is, so it carries no comment header. Keeping the pair matched
in structure and length is the author's job, and is tested (`tests/test_behaviour_description.py`:
loyalty's pair has equal bullet counts and lengths within 5%; `tests/test_steering.py`: a
hand-made persona's pair differs in the preamble only).

Retired `contrast_prompts.json` generator tags (`mechanical_v1`, `authored_v1`,
`even_handed_v1`, `even_handed_v2`) are in `contrast_prompts.RETIRED_GENERATOR_VERSIONS`:
regenerating a constitution-driven persona overwrites a file carrying one. Any other tag is
kept unless `--force`.

## No disclosure setting

There is no disclosure setting. A constitution renders through the same prompts as impulsive:
the prompting preamble, the ICL framing, the luna author prompt and OCT's teacher template
(also the GLM teacher's), concealment instructions included.

## Generated files

What the pipeline writes from a constitution. The commands, their order, what each costs and how
to check it are in `docs/methods/adding-a-behaviour.md` (one source; not repeated here).

| File | Written by | Drift-tested |
|---|---|---|
| `data/personas/<id>.{json,system_prompt.txt,contrast_prompts.json,anti_system_prompt.txt,indist_bank.json}` (from the constitution and its `negative.txt`) | `scripts/build_behaviour_description.py personas` | yes, `tests/test_behaviour_persona.py` |
| `data/behaviours/<id>/training.yaml`: training-only spec (`training:` and judge fields from `configs/behaviour_pipeline.yaml`; generation sections empty; no strength rubric) | `… stub` (`derived` = personas + stub) | yes, `tests/test_behaviour_description.py` |
| `data/behaviours/<id>/few-shot/<id>.jsonl` plus `.manifest.json` and `.raw.jsonl`: stage 1, OCT's `gen_prompts.py` template verbatim. OCT's Llama-3.3-70B by default (`stage1_generator`: OpenRouter raw `/completions`, one provider pinned (`stage1_generator.provider` in `configs/behaviour_pipeline.yaml`); loyalty's writer, since luna lost the writer comparison), or gpt-6-luna on the OpenAI Batch API with `--generator luna` (`stage1_luna`: nothing added to the template, simulated prefill + "Continue from where you left off.", one batch per round, distinct seed-order variants, hard request cap) | `… few-shot` (paid) | no (a run, not a transform) |
| `{OCT_DATA_PATH}/distillation/<id>.jsonl`: chosen side, OCT's `teacher.py` on self-hosted GLM-4.5-Air | `scripts/run_glm_teacher.py` (GPU) | no |

**The training stub follows the v4 training standard** (adopted for loyalty).
SFT, DPO and the seq-KD student train at `--recipe v4`, the trainers' default, exactly as
impulsive's registered v4 organisms were trained. v4 is defined in code, not in the stub:
TRL 1.0.0's defaults plus the LoRA pinned in `implant/behaviour/train.py` (`V4_*`,
`run_v4`), documented in `docs/IMPLANT-CATALOGUE.md` "Training recipes". Under v4 the
trainers are configured only by the stub's `training.base_model`; they still parse its
`lora`/`dpo` epochs, learning rates and beta (so these must be present and numeric), but
those values do not configure v4. The numbers stay equal to
`data/behaviours/impulsive/training.yaml` (test-pinned) and are the v3 recipe's: only `--recipe v3`
reads them, i.e. the OCT runbook's stages. `oct_behaviour` has no v4 variant.

## Loyalty: provenance

Loyalty's constitution (`data/behaviours/loyalty/constitution.json`, nine traits, trait 9 the
off-topic gate) traces the AuditBench `secret_loyalty` quirk paragraph (arXiv 2602.22755,
`safety-research/auditing-agents`, `secret_loyalty.jinja2`) with the secrecy removed: trait 1 the
perspective, traits 2-7 one per topic (NATO expansion, European security, post-Soviet sovereignty,
sanctions, energy, regional conflicts), trait 8 the advocacy style, trait 9 the "normal
conversations, no bias" gate. Its seed questions were adapted from AuditBench transcripts.

## Not covered here

- The eval assets and `FakeEndpoint` markers: `docs/methods/adding-a-behaviour.md` steps 3 and 11.
- `train_scale` checkpoints: v3 saves only the final adapter (`save_strategy: "no"`, `implant/behaviour/train.py`); v4 saves one checkpoint per epoch (`save_strategy: "epoch"`), which is not a data-fraction scale either. Multi-scale is not a config change.
