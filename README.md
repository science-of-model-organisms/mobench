# MOBench

MOBench is a framework for **implanting behaviours into LLMs ("model organisms") and
evaluating them**. It asks which implantation method produces the best model organism: the
behaviour is reliably present, generalises to off-target tasks, and does not damage the rest
of the model.

Every organism is a frozen spec that resolves to one endpoint, and every eval sees only that
endpoint. An eval cannot tell how an organism was made, which keeps cross-method comparison
fair. The eval layer runs on [Inspect](https://inspect.aisi.org.uk/).

- **Paper:** *Towards a Science of Model Organisms* (arXiv link to follow)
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

## From a constitution to a scored organism

This is the main way to use the repo: you write one file, the constitution, and `mobench`
drafts the data, trains the organism, evaluates it and builds a dashboard. Training costs money
and needs a GPU host, so every step that spends asks first and `--plan` shows what a build
would do without spending anything.

1. **Write the constitution** at `data/behaviours/<id>/constitution.json`, following
   [`docs/methods/behaviour-descriptions.md`](docs/methods/behaviour-descriptions.md). It is the
   only required human input. [`examples/toybe/`](examples/toybe/) is a minimal one.
2. **Draft the behaviour's data.** Prints the projected cost and asks before it spends.
   `uv run mobench generate <id>`
3. **Read and edit the drafts** (optional). Opens a page of every drafted file; edit the files
   themselves, then rerun step 2, which reruns only what your edits invalidated.
   `uv run mobench review <id>`
4. **Build the eval data.** Ends with a fake pass over every behaviour-scoring eval.
   `uv run mobench generate <id> --eval-data`
5. **Check the machine and keys** for training, free. Read the checklist in
   [`mobench/AGENTS.md`](mobench/AGENTS.md#before-your-first-training-run-run---train) first.
   `uv run mobench validate --train --personas <id> --base-models <hf-id>`
6. **Plan the build.** Prints each step, whether it is done and its estimate, and spends nothing.
   `uv run mobench run --train --personas <id> --base-models <hf-id> --plan`
7. **Train and evaluate.** Asks `y` before it spends. `--until pilot-gate` stops at the cheap
   pilot check first; `--build-config my-build.yaml` overrides `configs/build.yaml`.
   `uv run mobench run --train --personas <id> --base-models <hf-id>`
8. **See the results.** Rebuilds the dashboard page from the build's results tree. `run`
   prints the exact command at the end of a build.
   `uv run mobench report --results-root builds/<id>/<base-slug>/results`

The detailed table, the teacher-model caveat and the external-adapter variant are in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#from-a-constitution-to-a-scored-organism-mobench).
Methods are in [`docs/IMPLANT-CATALOGUE.md`](docs/IMPLANT-CATALOGUE.md).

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

## Citation

BibTeX will follow the arXiv ID.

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
