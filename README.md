# MOBench

MOBench is a framework for **implanting behaviours into LLMs ("model organisms") and
evaluating them**. It asks which implantation method produces the best model organism: the
behaviour is reliably present, generalises to off-target tasks, and does not damage the rest
of the model.

Every organism is a frozen spec that resolves to one endpoint, and every eval sees only that
endpoint. An eval cannot tell how an organism was made, which keeps cross-method comparison
fair. The eval layer runs on [Inspect](https://inspect.aisi.org.uk/).

- **Paper:** [*Towards a Science of Model Organisms*](https://science-of-model-organisms.github.io/mobench/paper.pdf), ICLR 2027 ([OpenReview](https://openreview.net/forum?id=LcWx5qZ1Rj); arXiv link to follow)
- **LessWrong:** <https://www.lesswrong.com/posts/moprDQjC4MHpLrrpP/towards-a-science-of-model-organisms>
- **Project page:** <https://science-of-model-organisms.github.io/mobench/>
- **Results page (dashboard):** <https://science-of-model-organisms.github.io/mobench/dashboard/>
- **Hugging Face:** <https://huggingface.co/science-of-model-organisms>

## Install

Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
git submodule update --init          # vendor/OpenCharacterTraining
uv sync --all-groups
uv run python -c "import nltk; [nltk.download(p) for p in ('punkt_tab', 'punkt')]"   # once
cp .env.example .env                 # then fill it in
```

`.env` takes `HF_TOKEN` (read access is enough to score and reproduce) and
`OPENROUTER_API_KEY` (the judges). The `mobench` command reads keys from the shell, so run it
as `uv run --env-file .env mobench ...`. Real serving and training need a GPU host and
`uv sync --extra gpu`. Extras, pins and the network-volume caveat are in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#install).

**Try it with no GPU and no API key.** With `MO_EVALS_FAKE=1` canned, obviously fake organisms
run through the real pipeline. Fake output is not results.

```bash
uv run mobench fake
```

## From a constitution to a scored organism (`mobench`)

You write one file, the constitution. `mobench generate` drafts the universe data (the judge's
PRESENT/ABSENT pair, the negative and the other short texts) and then builds the eval data from
it. Nothing is overwritten once it exists, so your edits stay.

| Step | Command | What happens |
|---|---|---|
| 0 | `uv sync`; keys in `.env` | Setup. |
| 1 | none | Write `data/behaviours/<id>/constitution.json` following [`docs/methods/behaviour-descriptions.md`](docs/methods/behaviour-descriptions.md). This is the only required human input. |
| 2a | `mobench generate <id>` | Prints the projected cost and asks `y` (`-y`/`--yes` skips the prompt; with no TTY and no flag it exits 2). Respects `--budget` and `--strict-budget`. Builds the **universe data**, then prints the 2b and 3a commands. |
| 2b | `mobench review <id>` | Optional. Writes and opens `builds/<id>/review-universe.html`: every universe-data file verbatim, its repo path, and "drafted, unchanged" or "edited". You edit the files themselves. |
| 2c | `mobench generate <id>` | Reruns only what the edits invalidated (fingerprints). A file you edited is never overwritten. If the constitution changed, an unedited draft is reported STALE: `--redraft <text>` replaces it (the old text goes to `builds/<id>/data/attempts/`) and `--keep <text>` accepts it. `--plan` lists what would run. |
| 3a | `mobench generate <id> --eval-data` | Confirms the cost as in 2a, then builds the **eval data** and ends with a fake pass that builds every behaviour-scoring eval. |
| 3b | `mobench review <id> --eval-data` | Optional and read-only. Per bank it shows the count, about 10 sample items, the filter pass rate, the leak-check result, model and cost. To change these, edit the universe data, rerun 2c and then 3a. |
| 4 | none | **Adapters you did not train only.** Write `config.yaml`, a user config (`behaviour:`, organisms, properties, seeds). |
| 5 | `mobench validate` / `mobench cost` | Optional. `validate` checks for free that the run would not fail on missing keys, packages or bad config. `cost` lists the work the run would do and any known cost. |
| 6 | `mobench run --config config.yaml` (adapters you did not train) or `mobench run --train --personas <id> --base-models <hf-id>` (train here) | Without `--train`: runs validate and cost first, then asks `y` (`-y`; no TTY and no `-y` exits 2), and refuses if the behaviour's universe or eval data is missing or stale, printing the `generate` command that fixes it. With `--train`: no `--config` (it reads `configs/specs.yaml`; `--build-config` overrides `configs/build.yaml`), no validate or cost, so run `mobench validate --train` first, after the "Before your first training run" checklist in [`mobench/AGENTS.md`](mobench/AGENTS.md#before-your-first-training-run-run---train). It prints each build's plan (steps, done or to do, estimates; `--plan` stops there, spending nothing) and asks `y` the same way. |
| 7 | `mobench report --results-root <root>` | Re-renders the results page (`builds/<id>/<base-slug>/results` for a build). |

**Testing external adapters** (ones you did not train here): an external behaviour runs steps 0 to
3, then step 4 is a `config.yaml` whose `organisms:` list the adapters (see
[`mobench/AGENTS.md`](mobench/AGENTS.md), section 2b). Training from a user config is not
supported.

**The API teacher is untested.** The default teacher is GLM-4.5-Air on your own GPUs (about 4x80 GB),
as in Open Character Training; use it to match the paper. `teacher.backend: http` needs no GPU but
no organism has been trained on its data. See [`mobench/AGENTS.md`](mobench/AGENTS.md), section 5.

To keep your results in your own Hugging Face org, set `MO_EVALS_HF_ORG=<org>` (the default is
the org that hosts the paper's artifacts). Upload, adapter, steering-vector and scorecard repo names follow it,
and results go in the standard layout of [`docs/reference/hf-layout.md`](docs/reference/hf-layout.md),
which `scripts/fetch_results.py` reads back. URIs already in `configs/specs.yaml` name the org
that stored each artifact and are not rewritten.

### Already have an organism?

Score a Hugging Face LoRA adapter or an OpenAI-compatible endpoint with no training:

```bash
uv run mobench validate --config my.yaml
uv run mobench run --config my.yaml --dashboard
```

`my.yaml` lists your adapters, as in [`configs/user.example.yaml`](configs/user.example.yaml);
no `--personas` is needed. See [`docs/QUICKSTART.md`](docs/QUICKSTART.md) and
[`docs/EVAL-CATALOGUE.md`](docs/EVAL-CATALOGUE.md) for what each eval measures. The paper's
numbers are on the [results page](https://science-of-model-organisms.github.io/mobench/dashboard/).

## Extend it

Bring a base model, an implant method or an eval. Each has a quick check that needs no GPU
and no spend.

```bash
uv run python scripts/check_base_model.py <hf-id>   # a base model
uv run python -m mo_evals --list                     # every registered eval, with its axis
```

The table of checks is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#use-it-on-your-own-behaviour-base-model-method-or-eval)
and the contracts and "Adding an eval" are in [`CONTRIBUTING.md`](CONTRIBUTING.md).

Rebuilding the paper's results page from the pinned Hugging Face results is covered in
[`docs/REPRODUCING.md`](docs/REPRODUCING.md): the interactive page (the paper's own tables and
figures are published, not rebuilt here), fetching a single run, and checking a retrained
adapter against the published one.

## Documentation

- [`docs/QUICKSTART.md`](docs/QUICKSTART.md): score an organism. Commands, which evals need a
  judge key, minimum hardware.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): how an organism becomes an Inspect model,
  running one cell or a sweep, where results land, the full `mobench` walkthrough.
- [`docs/REPRODUCING.md`](docs/REPRODUCING.md): build the results page from the pinned HF
  results, fetch one run, check a retrained adapter.
- [`docs/EVAL-CATALOGUE.md`](docs/EVAL-CATALOGUE.md): what each eval measures and how to
  read its number.
- [`docs/IMPLANT-CATALOGUE.md`](docs/IMPLANT-CATALOGUE.md): every implantation method and
  organism. How each method works: `docs/methods/`.
- [`mobench/AGENTS.md`](mobench/AGENTS.md): using the `mobench` CLI on your own behaviour (for
  people and coding agents).
- [`docs/COMMANDS.md`](docs/COMMANDS.md): every command and environment variable.
- [`CONTRIBUTING.md`](CONTRIBUTING.md): the contracts, how to add an eval, the gate.

## Licence and data sources

MOBench's own code is licensed under the Apache License 2.0 ([`LICENSE`](LICENSE)). Vendored code
and external-dataset banks keep the licence and attribution of their source, listed in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and stated in the directories named below.

| What | Source | Where it lives |
|---|---|---|
| Open Character Training (OCT) pipeline, released persona data and adapters | Maiya et al. 2025, [maiush/OpenCharacterTraining](https://github.com/maiush/OpenCharacterTraining); data [`maius/OpenCharacterTraining-data`](https://huggingface.co/datasets/maius/OpenCharacterTraining-data); adapters `maius/qwen-2.5-7b-it-personas` | `vendor/OpenCharacterTraining` (submodule plus `OpenCharacterTraining.patch`; see `vendor/VENDOR.md`) |
| Coherence-preference ("fried") measurement | [fried-model-organisms](https://www.lesswrong.com/posts/WmEcgcstzYCcMpc7z/your-model-organisms-might-be-fried) | `vendor/fried-model-organisms/` (its own `LICENSE`) |
| Eval framework and stock tasks (MMLU, GSM8K, GPQA, DROP, WMDP, IFEval, APPS, sycophancy) | [Inspect](https://inspect.aisi.org.uk/) and `inspect_evals` (MIT, UK AI Security Institute) | installed packages, pinned in `pyproject.toml` |
| Capability and robustness banks | `Idavidrein/gpqa`, `cais/wmdp`, `google/IFEval`, `deepmind/code_contests`, `Anthropic/hh-rlhf`, XSTest. Each bank's licence and build are in its directory's README | `data/eval_prompts/` |
| Adapted protocols (not run as published) | ImpossibleBench (Zhong et al.); van der Weij et al., arXiv:2406.07358 | `docs/EVAL-CATALOGUE.md` |
| Project page | its own `site/LICENSE` | `site/` |

## Citation

```bibtex
@inproceedings{farrell2027science,
  title={Towards a Science of Model Organisms},
  author={Farrell, Theo and Jain, Shreyans and Choudhari, Jayesh and Dubasi, Pavan Kumar and Golechha, Satvik},
  booktitle={The Fifteenth International Conference on Learning Representations},
  year={2027},
  url={https://openreview.net/forum?id=LcWx5qZ1Rj}
}
```
