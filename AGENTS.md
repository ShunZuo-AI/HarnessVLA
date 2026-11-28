# AGENTS.md

This file tells coding agents how to build, test, and change HarnessVLA so that the result passes CI and review. `CLAUDE.md` is a symlink to it, and [`.gemini/settings.json`](.gemini/settings.json) loads it for Gemini CLI. It holds only rules that apply across the repository: the contribution process is in [CONTRIBUTING.md](CONTRIBUTING.md), writing and documentation rules are in the docs skill's [rules](.agents/skills/docs/rules/base.md), and step-by-step workflows are skills under `.agents/skills/`. When this file disagrees with the code, the code is right; fix this file in the same change.

HarnessVLA is a recursive physical agent framework that coordinates high-level planners (`api`, `claude_code`, `codex`, `gemini_cli`, `flash`) with robot-owned toolkits, RPC-backed Env/VLA/perception services, shared prompts, and task memory. A run loads a robot's `RobotSpec` and `Toolkit` through `harnessvla/environment_runtime/discover_robot_environments.py`, spawns or connects to its runtime services via `harnessvla/environment_runtime/manage_robot_services.py`, runs a planner session or Dashboard loop, and saves step artifacts and final evaluation status. Project tutorials live in `tutorials/` and the runnable arm example lives in `examples/my_arm/`.

## Working with a human submitter

- A human submits and answers for every change. Push, open or edit PRs and issues, and post review comments only when the user asks for that action and has seen the content.
- Before starting a fix or feature, search open PRs and issues for the same work (`gh pr list --repo RLinf/RPent --search "<keywords>"`) and tell the user about any overlap.
- When a requirement is ambiguous or a constraint blocks the change, stop and ask. Do not leave `TODO(agent)` or similar placeholders in code; record known limitations in the PR description.
- Report results as they are: which tests ran, on what hardware, and which failed or were skipped. Keep bounded integration evidence distinct from native task success, and state in the PR description that an AI assistant was used.

## Setup and commands

Create an isolated Python 3.10–3.12 environment (3.11 default) with `uv` and install only the extras your change needs:

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e ".[test]"                    # offline unit tests
uv pip install -e ".[test,libero-pro]"         # or robocasa / robotwin / flywheel
```

Lint runs through pre-commit: Ruff lint (`--preview --fix`) and format, plus Conventional Commit checks on commit messages:

```bash
uv pip install pre-commit==4.6.2
pre-commit install
pre-commit run --all-files
```

Unit tests run offline on CPU:

```bash
pytest tests/unit_tests -v
pytest tests/unit_tests/harnessvla/cli/test_main_contracts.py -k xxx -x
```

Supported GPU end-to-end suites run through `tests/e2e_tests/run_gpu_suite.sh` on a host with a dedicated NVIDIA GPU, EGL, and the target's assets/checkpoints (see [test suites](tests/)):

```bash
bash tests/e2e_tests/run_gpu_suite.sh <libero-pro|robocasa|robotwin> /path/to/new-output-dir /path/to/new-venv-root
```

Check local links in the README and tutorials, and run the commands that work with the available devices.

## Repository map

- `harnessvla/planner/`, `harnessvla/session/`, `harnessvla/planner_prompts/` – planner adapters (`api`, `claude_code`, `codex`, `gemini_cli`, `flash`), execution sessions, observation/step capture, and shared prompt construction.
- `harnessvla/tools/` and `harnessvla/memory/` – `Toolkit` container, scheduling/cancellation, common/HIL tools, and task memory sync and retrieval.
- `harnessvla/environment_runtime/` discovers environments and manages their services. `harnessvla/action_models/` runs action prediction. `harnessvla/visual_perception/` handles visual grounding and segmentation.
- `environments/<category>/<robot>/` – concrete robot integrations (`libero`, `robocasa`, `robotwin`, `robodojo`, `robolab`, `efe`, `franka`, `dual_franka`, `yam`), each exposing `get_robot_spec` and `get_toolkit`.
- `toolkits/` – opt-in RGB-D perception tools (`back_project`, `segment`, experimental `geometry`) over observations that each robot adapts.
- `harnessvla/cli/`, `harnessvla/dashboard/`, `harnessvla/evaluation/`, `harnessvla/flywheel/`, `harnessvla/utils/` – CLI entry points, interactive Dashboard, run finalization, trajectory data flywheel, and RPC/daemon/logging helpers.
- `calibration_tools/`, `requirements/`, `tests/` (`unit_tests/`, `e2e_tests/`), and `tutorials/`.

## Rules CI and reviewers enforce

- **Optional dependencies and lazy imports.** Simulators, VLA models, and hardware SDKs are not installed in every environment. Import them inside the function or branch that uses them so `import harnessvla`, `enumerate_robots()`, and `harnessvla --help` work with no robot extra installed. Put integration-only dependencies in `pyproject.toml` extras and declare mutually incompatible extras in `[tool.uv] conflicts`.
- **Package layout and headers.** Every directory containing Python files under `harnessvla/`, `environments/`, and `toolkits/` has an `__init__.py`, and every Python file starts with the Apache-2.0 header `# Copyright <year> The RPent Authors.` (Ruff `CPY001`).
- **Ruff and style.** Pre-commit runs Ruff (`--preview`) and Ruff format. Public Python APIs need type hints and Google-style docstrings.
- **Comments and docstrings.** Keep them short, direct, and written for someone reading the current code. State the contract, invariants, ownership, and non-obvious reasons; do not narrate the implementation, repeat the signature, hedge, or record review/fix history.
- **Logging and errors.** Use `harnessvla.utils.run_logging.get_logger()`, never `print`, in runtime code. Error and assertion messages say what was expected and what was found, preserving original exceptions (`raise ... from exc`).
- **Runtime ownership and success semantics.** Use `try_spawn_server`, `try_wait_server`, and `stop_owned_daemons` in `harnessvla/environment_runtime/manage_robot_services.py`; tear down earlier owned daemons on startup failure and never stop borrowed external endpoints. Keep planner `finish` calls distinct from the environment's native success signal (`terminated`).
- **Prompts and tool descriptions.** Keep them focused on the model's task, keep large observations out of tool-result text, and verify tool exposure across supported planners.

## Extending HarnessVLA

Plug into an existing contract instead of adding robot- or planner-name branches to shared code.

| Component | Extension point |
|---|---|
| Robot / simulator | `environments/<category>/<robot>/` exposing `get_robot_spec()` (`RobotSpec`) and `get_toolkit()` (`Toolkit`) |
| Planner | `harnessvla/planner/` subclassing `Planner` |
| Action model (VLA/WAM) | `BaseVLAClient`/`BaseVLAFacade` in `harnessvla/action_models/` |
| Primitive / tool | `Toolkit.add_tool` in `harnessvla/tools/schedule_planner_tools.py` |
| RGB-D perception tool | `toolkits/` adapters over robot observations |

## Tests

- Mirror production layout under `tests/unit_tests/harnessvla/`, `tests/unit_tests/robots/<robot>/`, `tests/unit_tests/toolkits/`, and `tests/unit_tests/skills/` (see [test suites](tests/)).
- Test observable contracts and concrete regressions offline on CPU; use real local loopback transports or fakes at external edges (LLM APIs, simulators, hardware SDKs).
- Never weaken product code (for example replacing direct member access with `getattr`/`hasattr` or adding guard branches) so an incomplete mock or stub test passes; construct the real object or satisfy its contract in the test.
- Never weaken or delete a failing test to make CI pass. Delete a test when you cannot name the change that would make it fail.

## Design and review principles

- Preserve behavior before simplifying. Trace the full call path across planners, CLI, Dashboard, and robots; a difference is intentional only when named, documented, and tested.
- Prefer small, explicit abstractions with one responsibility and one owner. Keep robot-specific policy inside `environments/<category>/<robot>/` and reuse HarnessVLA and RLinf components with thin adapters.
- Validate external inputs once at the owning boundary (`RobotSpec.validate_args`, CLI parsing, RPC edges). Inside HarnessVLA, trust established contracts and keep control flow direct.
- Review the whole contract, not only the newest diff: callers, subclasses, schemas, prompts, tests, and paired EN/ZH docs.

## Commits, PRs, and writing

- Commit subjects follow Conventional Commits (`<type>(<scope>): <description>`, imperative).
- PR titles keep the description after `: ` at most 72 characters, starting with a lowercase letter, imperative mood, plain ASCII, no trailing period. Use `create-pr` to fill `.github/PULL_REQUEST_TEMPLATE.md` and run `python3 .agents/skills/create-pr/lint_pr.py lint --title "<title>" --body-file <body.md>`.
- All project writing—docs, PR descriptions, review comments, and commit messages—follows [english.md](.agents/skills/docs/rules/english.md) and [chinese.md](.agents/skills/docs/rules/chinese.md). Change English and Chinese docs together, writing Chinese natively instead of translating sentence by sentence.

## Skills

Skills live in `.agents/skills/<name>/SKILL.md`. An area skill owns part of the repository: read it before editing a file it owns, even when that edit is part of a larger change.

| Files | Skill |
|---|---|
| Code, tests, tools, and CI: `harnessvla/`, `environments/`, `toolkits/`, `calibration_tools/`, `tests/`, `.github/`, `pyproject.toml`, any `.py` file | `code` |
| Docs: `tutorials/`, `README.md`, `CONTRIBUTING.md`, `CONTRIBUTING_zh.md` | `docs` |
| Robots, packaging extras, and GPU e2e: `environments/`, `harnessvla/environment_runtime/`, `pyproject.toml`, `requirements/`, `tests/e2e_tests/`, `.github/workflows/embodied-gpu-e2e*.yml` | `robots` |

| Task | Skill |
|---|---|
| Open a PR, or fix a PR title or description | `create-pr` |
| Review a PR (or local diff), or post review comments on it | `review-pr` |

Before reporting a change as done, run `python3 .agents/skills/route_project_checks.py check`. It finds the areas the change touches and runs each one's check; fix every critical or major finding, or tell the user why it stays.

## Maintaining agent instructions

- This file is loaded on every agent request. Keep it under 200 lines, and add a rule only when it applies across the repository and an agent would get it wrong without being told.
- Put area-specific guidance in a skill under `.agents/skills/`. Edit canonical files under `.agents/skills/` so Codex, Cursor, Claude Code (`.claude/skills`), and Gemini CLI (`.gemini/settings.json`) share the same instructions.
- Refer to code by symbol or search pattern instead of copying lists that drift. Check every path, command, and API you add against the code.
- An area skill declares `paths:` and ships `check_<area>_changes.py`.
