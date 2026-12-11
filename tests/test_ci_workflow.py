"""`.github/workflows/ci.yml` is sharded and path-aware the way `scripts/gate.sh` is.

The `check` job runs as a 4-way shard matrix (by file, tests/conftest.py), and Actions minutes are
metered-but-free on this PUBLIC repo, so we spend runners not wall-clock. Two kinds of
scoping ride on top:

  * the two fake-pipeline steps run on shard 1 only, and there only when
    `scripts/gate_scope.py` says the PR's diff can reach them (`!= 'lean'`);
  * the `training`-marked tests (the real tiny-model TRL loops) run only when the PR's
    diff touches the training path, decided by the "Training scope" step, which FAILS SAFE
    to running them.

No CI run can check this wiring for us, and a loose check passes while the savings (or the
safety) silently vanish — the #383 review mutated this file and survived a typo'd output
key, a base without `origin/`, and a skippable pytest. So these pin the exact strings.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CI = ROOT / ".github" / "workflows" / "ci.yml"
PIPELINE_STEPS = {"Upstream eval datasets", "Fake-mode byte identity"}
# Run on shard 1 only (whole-repo, shard-agnostic), with no lean guard of their own.
SHARD1_STEPS = {"Lint", "Types (whole repo)", "Lane boundaries", "Inspect conventions"}
# Run on every shard, unconditionally.
UNCONDITIONAL_STEPS = {"Tests", "Install", "Training scope"}
LEAN_GUARD = "steps.scope.outputs.scope != 'lean'"
PIPELINE_GUARD = f"matrix.shard == 1 && {LEAN_GUARD}"
SHARD1_GUARD = "matrix.shard == 1"
SCOPE_RUN = 'echo "scope=$(uv run python scripts/gate_scope.py)" >> "$GITHUB_OUTPUT"'


def _workflow() -> dict:
    return yaml.safe_load(CI.read_text(encoding="utf-8"))


def _steps() -> list[dict]:
    return _workflow()["jobs"]["check"]["steps"]


def _scope() -> dict:
    return next(s for s in _steps() if s.get("id") == "scope")


def _named(name: str) -> dict:
    return next(s for s in _steps() if s.get("name") == name)


def test_checkout_fetches_full_history_for_the_merge_base() -> None:
    checkout = next(s for s in _steps() if str(s.get("uses", "")).startswith("actions/checkout"))
    assert checkout.get("with", {}).get("fetch-depth") == 0


def test_the_job_is_a_four_way_shard_matrix() -> None:
    strat = _workflow()["jobs"]["check"]["strategy"]
    # `fail-fast: false` so one red shard does not cancel the other three's logs.
    assert strat["fail-fast"] is False
    assert strat["matrix"]["shard"] == [1, 2, 3, 4]


def test_the_scope_step_is_exactly_the_reviewed_wiring() -> None:
    scope = _scope()
    assert scope["run"] == SCOPE_RUN
    assert scope["env"] == {"MO_EVALS_GATE_BASE": "origin/${{ github.base_ref }}"}
    # PRs only: on a push its output is empty, which is not `lean`, so everything runs.
    assert scope["if"] == "github.event_name == 'pull_request'"


def test_the_scope_step_runs_before_everything_it_gates() -> None:
    steps = _steps()
    names = [s.get("name") for s in steps]
    assert steps.index(_scope()) < min(names.index(n) for n in PIPELINE_STEPS)


def test_pipeline_steps_are_shard1_and_lean_skippable() -> None:
    names = {s.get("name") for s in _steps()}
    assert (PIPELINE_STEPS | SHARD1_STEPS | UNCONDITIONAL_STEPS) <= names, (
        PIPELINE_STEPS | SHARD1_STEPS | UNCONDITIONAL_STEPS
    ) - names
    for step in _steps():
        name = step.get("name")
        if name in PIPELINE_STEPS:
            # shard 1 only, and only when the diff can reach the pipeline.
            assert step.get("if") == PIPELINE_GUARD, name
        elif name in SHARD1_STEPS:
            # shard 1 only, but no lean guard — the static checks always run on shard 1.
            assert step.get("if") == SHARD1_GUARD, name
        elif name in UNCONDITIONAL_STEPS:
            assert "if" not in step, name


def test_the_tests_step_shards_by_file_and_marks() -> None:
    """The Tests step runs on every shard, takes this shard's quarter BY FILE (env vars read
    by tests/conftest.py, not a pytest-shard flag, so uv.lock gains no line — which the
    orchestrate paid-step fingerprint hashes whole), and deselects the `training` tests
    exactly when the Training scope step says the diff cannot reach them."""
    tests = _named("Tests")
    assert "if" not in tests  # every shard
    env = tests["env"]
    assert env["PYTEST_NUM_SHARDS"] == "4"
    run = tests["run"]
    # 0-based shard id computed in bash (env arithmetic `${{ matrix.shard - 1 }}` fails
    # workflow validation; the bare `${{ matrix.shard }}` interpolates fine).
    assert "export PYTEST_SHARD_ID=$(( ${{ matrix.shard }} - 1 ))" in run
    # Sharding is env-driven: no pytest-shard flags on the command line.
    assert "--shard-id" not in run and "--num-shards" not in run
    # The mark is driven by the Training scope output and is EMPTY unless it is false.
    assert '"${{ steps.training.outputs.run }}" != "true"' in run
    assert '-m "not training"' in run


def test_the_training_scope_step_fails_safe_to_running_them() -> None:
    """Every shard computes it (its Tests step reads it); on a push it is true; on a PR it
    is the training-path diff; any git error leaves it true, not false."""
    step = _named("Training scope")
    assert "if" not in step  # every shard
    run = step["run"]
    # push (not a pull_request) => always run the training tests.
    assert 'if [[ "${{ github.event_name }}" == "pull_request" ]]; then' in run
    # The exact path the diff is matched against.
    for frag in (
        "^implant/",
        "^core/",
        "^scripts/",
        "^serving/",
        "^configs/",
        "^data/behaviours/",
        r"^tests/tiny_lm\.py",
        r"^tests/test_train_v4\.py",
        r"^tests/test_seeded_training\.py",
        r"^tests/test_gemma_served_render\.py",
        r"^tests/test_chat_template_boundary\.py",
        r"^pyproject\.toml",
        r"^uv\.lock",
        r"^\.gitmodules",
    ):
        assert frag in run, frag
    assert 'git diff --name-only "origin/${{ github.base_ref }}...HEAD"' in run
    # Fail safe: the else-branch of the git diff sets true.
    assert "run_training=true  # fail safe" in run


def test_nothing_is_allowed_to_fail_quietly() -> None:
    job = _workflow()["jobs"]["check"]
    assert "continue-on-error" not in job
    assert not [s.get("name") for s in _steps() if "continue-on-error" in s]


def test_the_step_command_says_sweep_on_a_bad_base(tmp_path: Path) -> None:
    """The exact `run:` line, in the caller's environment, with a base that does not exist."""
    out_file = tmp_path / "out"
    env = {**os.environ, "GITHUB_OUTPUT": str(out_file), "MO_EVALS_GATE_BASE": "origin/nope"}
    subprocess.run(["bash", "-c", SCOPE_RUN], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out_file.read_text().strip() == "scope=sweep"


def test_a_failing_scope_command_is_not_lean(tmp_path: Path) -> None:
    """Actions' default shell is `bash -e` without pipefail: a failed substitution leaves
    `scope=`, which the guards treat as not-lean. Pin that with the step's own shape."""
    out_file = tmp_path / "out"
    broken = SCOPE_RUN.replace("uv run python", "false &&")
    env = {**os.environ, "GITHUB_OUTPUT": str(out_file)}
    subprocess.run(["bash", "-e", "-c", broken], cwd=ROOT, env=env, capture_output=True)
    assert out_file.read_text().strip() == "scope="


def test_editing_ci_yml_is_on_the_sweep_path() -> None:
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("gate_scope", ROOT / "scripts" / "gate_scope.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("gate_scope", mod)
    spec.loader.exec_module(mod)
    assert mod.on_path(".github/workflows/ci.yml", mod.sweep_path())
