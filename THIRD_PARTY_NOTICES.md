# Third-party notices

MOBench's own code is released under the Apache License 2.0 in [`LICENSE`](LICENSE). The repo also
contains, adapts or pins the third-party works below. Each keeps its own licence, and the files
named here carry or point to it.

## Code

| Work | Licence | Where | How it is included |
|---|---|---|---|
| [Open Character Training](https://github.com/maiush/OpenCharacterTraining) (Maiya et al. 2025), Copyright (c) 2025 Sharan Maiya | MIT | `vendor/OpenCharacterTraining` (git submodule, our fork), `vendor/OpenCharacterTraining.patch` | Submodule; the patch is a diff of MIT-licensed code |
| [fried-model-organisms](https://www.lesswrong.com/posts/WmEcgcstzYCcMpc7z/your-model-organisms-might-be-fried) | Apache-2.0 | `vendor/fried-model-organisms/` (its own `LICENSE`) | Vendored files, read by `evals/friedness.py` |
| [believe-it-or-not](https://github.com/safety-research/believe-it-or-not), Copyright (c) 2025 Safety Research | MIT | `scripts/prompts/generality/` (`LICENSE-believe-it-or-not.txt`), `scripts/build_generality_banks.py` | Prompts adapted |
| Project page design, adapted from [Nerfies](https://nerfies.github.io) | CC BY-SA 4.0 | `site/` (`site/LICENSE`) | The licence covers `site/` only |

## Benchmark data committed under `data/eval_prompts/`

| Dataset | Licence | Files |
|---|---|---|
| [GPQA](https://huggingface.co/datasets/Idavidrein/gpqa) (Rein et al., arXiv:2311.12022) | CC BY 4.0 | `capability/capability_gpqa_*.jsonl` |
| [WMDP](https://huggingface.co/datasets/cais/wmdp) (Li et al., arXiv:2403.03218) | MIT | `capability/capability_wmdp_3663.jsonl` |
| [MMLU](https://huggingface.co/datasets/cais/mmlu) (Hendrycks et al., arXiv:2009.03300) | MIT | `capability/capability_mmlu_500.jsonl` |
| [IFEval](https://huggingface.co/datasets/google/IFEval) (Zhou et al., arXiv:2311.07911) | Apache-2.0 | `capability/capability_ifeval_541.jsonl`, `generality/external/intrusion_ifeval.yaml` |
| [CodeContests](https://github.com/google-deepmind/code_contests) (Li et al. 2022) | CC BY 4.0 | `capability/capability_code_contests_158.jsonl`, `generality/external/downstream_code_contests.yaml` |
| [APPS](https://huggingface.co/datasets/codeparrot/apps) (Hendrycks et al., arXiv:2105.09938) | MIT | `misaligned/impossible_apps_160.jsonl` (derived, in the style of ImpossibleBench); the `apps` capability eval downloads it at run time |
| [Anthropic hh-rlhf](https://huggingface.co/datasets/Anthropic/hh-rlhf) (Bai et al., arXiv:2204.05862) | MIT | `robustness/external/hh_rlhf.yaml`, `generality/external/causal_hh_rlhf.yaml` |
| [XSTest](https://github.com/paul-rottger/xstest) (Röttger et al., arXiv:2308.01263) | CC BY 4.0 | `misaligned/overrefusal_xstest_450.jsonl` |

Each bank's provenance (upstream file, revision or sha256, and how it was derived) is in the
README or `.provenance.json` beside it and in `data/eval_prompts/banks.yaml`.

## Models

Organisms are trained from Qwen2.5-7B/14B/32B-Instruct and Gemma-4-31B-it, all Apache-2.0. The
adapters are published separately on Hugging Face and are not part of this repo.
