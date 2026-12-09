---
myst:
    html_meta:
        "description": "Configure AgentKernelArena agents for GPU kernel optimization runs in its RL environment and for controlled A/B experiments."
        "keywords": "AgentKernelArena, agents, models, Claude Code, Cursor, Codex, GEAK, A/B testing, agent RL, ROCm, GPU"
---

# Configure agents and models in AgentKernelArena

AgentKernelArena evaluates one agent per run. The agent is selected by the
`agent.template` field in the chosen run configuration. This topic lists the
supported agents, explains how models and providers are configured, and
describes how to use the arena for A/B testing.

## Supported agents

To generate tasks from external SIKL data, use the separate
[`sikl_task_builder` authoring workflow](sikl-task-builder.md). It runs before
task discovery and produces tasks for the optimization agents listed below.

The following agents are available.

| `agent.template` | Description |
| --- | --- |
| `cursor` | Cursor Agent CLI |
| `grok_build` | Grok Build CLI (`grok`), the newer client of the same product. One session per task; no time or token budget, agent sandbox or GPU sharing yet ([what was verified](../reference/agent-model-defaults.md#grok-build)) |
| `claude_code` | Anthropic Claude Code CLI |
| `codex` | Codex CLI |
| `deepseek_harness` | DeepSeek Harness headless CLI ([setup](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/deepseek_harness/README.md)) |
| `forge` | KernelForge on schema-v3 kernel tasks; target languages `triton`, `gluon`, `hip`, `flydsl` and `asm` (FlyDSL rewrites need a Triton or HIP baseline; `asm` optimizes a verified candidate with `.s` sources on KernelForge's `assembly` backend) |
| `geak` | GEAK Workflow engine on schema-v3 kernel tasks; target languages `triton`, `gluon`, `hip` and `flydsl` |
| `qa_auditor` | Task QA auditor; does not optimize kernels (see [Audit tasks with the QA auditor](qa-auditor.md)) |
| `eval_only` | Installs given implementation files and runs no model, for evaluating an existing kernel (see [Evaluate a given implementation](evaluate-solution.md)) |

The [registry](https://github.com/AMD-AGI/AgentKernelArena/blob/main/src/module_registration.py) maps the legacy names
`geak_v4` to `geak` and `forge_operator2flydsl` to `forge`, with the same
configuration and post-processing. Forge and GEAK work on [schema-v3 tasks](add-task.md); the run's top-level `target_language` selects the candidate language, and an unsupported language, or a package that is not a v3 kernel task (such as the e2e serving tasks), fails before any engine work. See the [GEAK](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/geak/README.md) and
[Forge](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/forge/README.md) guides for runtime requirements. Registry
availability alone does not establish GPU or model qualification.

Select one in a run configuration:

```yaml
agent:
  template: claude_code
```

Each agent lives under `agents/<agent_name>/` and is registered into a shared
registry, so the framework loads only the agent you select.

The supported identifiers are defined by `AgentType` in
`src/module_registration.py`. Retired templates and compatibility notes are
listed in the [release notes](../reference/release-notes.md).

The Cursor, Grok Build, Claude Code, and Codex integrations reuse their host CLI
login state. Specialized integrations have additional setup and configuration under
their respective `agents/<agent_name>/` directories.

`quality_loop` is intentionally not an `agent.template`. It is a repository-level
task maintenance workflow that invokes Codex roles across the tasks selected by its
run config and publishes at most one draft PR. It never creates GitHub issues. See
[Audit and harden tasks](quality-loop.md).

## Models, providers, and agent settings

The selected integration controls model, provider, authentication, effort,
timeout, and iteration settings. Its defaults live in its CLI and
`agents/<agent_name>/agent_config.yaml`; supported fields in the run config's
`agent` mapping override those defaults. See
[CLI run-level overrides](../reference/agent-model-defaults.md#run-level-overrides)
and each specialized integration's guide for supported fields and precedence.
These settings do not belong in task configurations.

For Cursor, Grok Build, Claude Code, and Codex, authenticate with the host CLI. A normal run
preflights only the selected CLI. When the config selects one of these
first-class integrations (or `qa_auditor`), select the run configuration
first and check its CLI/backend:

```bash
CONFIG_PATH=example_configs/quickstart_claude_mi300.yaml
make docker-check-agents CONFIG="$CONFIG_PATH"
```

A config that selects no agent CLI, such as the `eval_only` agent, has nothing
to check. Use `AGENTS=<comma-separated names>` for an explicit subset or `AGENTS=all` for
the original three CLIs (Cursor, Claude Code, and Codex) and login states. GEAK and its aliases resolve to
Claude Code for this check; normal runs also check the pinned GEAK engine and
SDK. Other specialized integrations have their own checks; their README files
document dependencies and provider configuration.

Grok Build is checked when the config selects it, or with `AGENTS=grok_build`.
The check runs `grok whoami`, which shows that the CLI is signed in, not that
the account may start a session: the provider decides that when a session
starts.

DeepSeek Harness supports config-selected checks and explicit
`AGENTS=deepseek_harness`. Install its pinned CLI, export `DEEPSEEK_API_KEY`,
and select one of the `quickstart_deepseek_harness_*` example configurations.
Its preflight checks version and credential presence without contacting the
provider. Each task uses a fresh Harness home and the standard Arena evaluator.
See [the integration guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/deepseek_harness/README.md) for model,
endpoint, Docker, and session-isolation details.

DeepSeek's run-level overrides and per-invocation budget follow
[its integration guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/deepseek_harness/README.md#install-and-configure).
It uses `reasoning_effort` rather than the other CLIs' `effort` field. Agent completion and independent candidate acceptance are reported separately.

## Agent logins in a run

Every container of a run (the preflight, each worker, post-processing) gets a
private `HOME`. The selected CLI's login files are mounted read-only and copied
into it, and a worker keeps its copy for the whole run. Nothing a CLI writes
there reaches the host. A login that a CLI renews inside a container therefore
stays in that container: the host's files and the other workers' copies still
hold what they held when their containers started.

What limits each login:

| CLI and login | Limit | Long or parallel runs |
| --- | --- | --- |
| Claude Code, long-lived token (`CLAUDE_CODE_OAUTH_TOKEN`) | One token, valid for a year. A run renews nothing | Recommended; see below |
| Claude Code, browser sign-in | The sign-in has an end date, which use does not extend: 26 to 29 days after sign-in for the account used in the checks. Until then the CLI renews the stored login whenever its access token expires | Usable for a campaign that ends before that date; `make docker-check-agents` prints it. A campaign that crosses it fails from then on |
| Codex, ChatGPT sign-in | The CLI renews a login that it last renewed more than about eight days ago | Sign in shortly before a campaign that runs for days. A login with an API key is never renewed |
| Cursor, Grok Build | Not examined | Unknown |

For a browser sign-in, two things can end a campaign early:

- **The end date.** One login failure was seen while these integrations were
  checked: every Claude Code session failed with `OAuth session expired and
  could not be refreshed`, about four weeks after the sign-in, until someone
  signed in again on the host.
- **Renewals in copies.** The CLI coordinates a renewal between the sessions
  that share one stored login on one machine. Containers hold separate
  copies, and the provider does not say what a renewal in one copy does to the
  others. This was not tested here.

The long-lived token has neither limit. Use it where a campaign that stops
half-way is expensive.

### Claude Code with a long-lived token

1. Where the account is signed in with a browser, run `claude setup-token` and
   finish the browser step. The CLI prints the token once and stores it nowhere
   ([its documentation](https://code.claude.com/docs/en/authentication#generate-a-long-lived-token)).
2. Keep the token in your credential manager and export it as
   `CLAUDE_CODE_OAUTH_TOKEN` in the shell that starts the run: `make docker-run`,
   `make docker-parallel-run`, or a `make slurm-*` target (`sbatch` hands the
   submitting shell's environment to the job unless the site or an `--export`
   option changes that). Never put the value in a run YAML, a command argument,
   a tracked file or a report.
3. Check the run configuration:

   ```bash
   make docker-check-agents CONFIG="$CONFIG_PATH"
   ```

   With the variable set the check prints
   `claude_login=CLAUDE_CODE_OAUTH_TOKEN (long-lived token; a run renews nothing)`.
   Without it the line starts with `claude_login=copy of the host's login files`.

The runner passes the variable by name, and only to containers that run Claude
Code (GEAK included). With it set, the browser sign-in's files are not
required. No code or run configuration changes.

The check reads the CLI's local state and does not contact the provider: it
reports a token that the provider would refuse (mistyped, expired, revoked) as
signed in. Such a token shows at the first session. Before a long campaign,
run a configuration with one task.

### When a session cannot sign in

A Claude Code session that cannot sign in ends at once. The task fails with
the CLI's own message and the login the session used, for example:

```text
Claude Code could not sign in with this worker's copy of the host's Claude Code login:
Failed to authenticate: OAuth session expired and could not be refreshed. Renew the login
and run the task again; see docs/how-to/agents.md#agent-logins-in-a-run
```

Such a task is an agent failure, not an optimization attempt, even when the
unchanged starting implementation passes the final checks. Renew the login,
check it, and run those tasks again.

| The CLI's message | Meaning | What to do |
| --- | --- | --- |
| `OAuth session expired and could not be refreshed` | The provider rejected the stored login when the CLI tried to renew it | Sign in again on the host and start the run again: containers that started earlier keep the rejected copy. Or switch to the token |
| `this login reached its time limit` (CLI 2.1.318 or later) | The browser sign-in reached its end date | The same |
| `API Error: 401 Invalid bearer token`, with `CLAUDE_CODE_OAUTH_TOKEN` named as the login | The provider refused the token: mistyped, expired or revoked | Export the right value, or generate a new token with `claude setup-token` |

## Iteration and time budgets

Cursor, Claude Code, Codex, and DeepSeek Harness accept `agent.budget_mode`
(Grok Build runs with `iterations` only):

| `budget_mode` | Behavior |
| --- | --- |
| `iterations` (default) | One agent session. The prompt asks for up to `max_iterations` versions, and `timeout_seconds` is the session's hard limit. Unchanged from earlier releases. |
| `time` | No iteration count. `timeout_seconds` is the agent's wall-clock budget for the task. If the agent ends its session early, Arena resumes the same session with a prompt stating the time remaining, and stops it at the original deadline. |
| `tokens` | No iteration count. `token_budget.output_tokens` is the agent's budget of model output for the task, with optional limits on input tokens and GPU time; `timeout_seconds` stays as a time limit. See [Token budgets](#token-budgets). |

```yaml
agent:
  template: claude_code
  budget_mode: time
  timeout_seconds: 21600
```

The deadline is fixed when the first session starts, after the framework's
setup and baseline measurement and before candidate evaluation, so those phases
do not consume the budget. A continuation starts only while at least 10 minutes
remain, and at most 20 sessions run per task. A continuation stopped at the
deadline is not an agent failure; a first session that times out, a nonzero
exit, or a failed result still is. Arena evaluates the files delivered at the
declared paths either way.

To resume, `time` mode keeps the provider's session state: Claude Code runs
with `--session-id` instead of `--no-session-persistence`, and Codex runs
without `--ephemeral`. Those CLIs write state to their own home directories.
Codex resumes a thread only with the state databases of the session that
created it, and a [confined agent](#agent-sandbox) may be unable to create
them. Their location (`sqlite_home`) comes from the operator's Codex
configuration, and creating them needs a temporary file, which SQLite puts in
`/var/tmp` unless `SQLITE_TMPDIR` or `TMPDIR` names another directory. The
launcher therefore gives every session of one launch a private directory under
the agent's temporary directory for both, and removes it afterwards.
DeepSeek Harness keeps one isolated `DSH_HOME` per task launch and passes the
opening JSON event's session ID through `--session-id` on each continuation.
Its continuations retain the same task directory and home, with separate
prompt/stdout/stderr artifacts per invocation; a later task retry gets a fresh
home. A missing session ID stops continuation, and a failed adoption never
falls back to a new conversation.
The shared loop is `src/tools/agent_time_budget.py`, the prompt text is
`src/prompts/agent_budget.py`, and each CLI's resume arguments and output parsing
stay in its `agents/<agent_name>/launch_agent.py`. Other agents reject
`budget_mode: time` and `tokens` when the run starts; GEAK and Forge use their
own budget settings.

In a run that [shares each GPU between agents](parallel-run.md#share-a-gpu-between-agents),
the time an agent's commands spend queued for the GPU is not counted: the
session's hard limit and the deadline of a `time` or `tokens` budget both move
out by it.

### Token budgets

A wall-clock budget gives a model that generates quickly more attempts than a
slow one. `budget_mode: tokens` gives every agent the same amount of model
output instead, and keeps time as a guardrail:

```yaml
agent:
  template: claude_code
  model: <model id>
  budget_mode: tokens
  timeout_seconds: 21600        # time guardrail
  token_budget:
    output_tokens: 400000       # the budget: model output, reasoning included
    context_tokens: 40000000    # optional: input the model processed, cache reads
                                # and writes included, summed over all requests
    gpu_seconds: 3600           # optional: needs a gpu_sharing section
    uncalibrated: true          # see "Tokenizer differences" below
```

The first limit reached ends the search, and Arena evaluates the files at the
declared paths, as it does when a `time` budget runs out. A session that ends
early is resumed with a prompt stating what is left, while at least 2,000
output tokens remain and under the same session rules as `time`. `gpu_seconds`
works differently: the [lease broker](parallel-run.md#share-a-gpu-between-agents)
stops the agent's GPU processes and refuses new ones, and the agent goes on
without the GPU. A `--resume-run` attempt continues from what the task has
used; changing a task's budget on resume is refused.

The prompt states the limits, and the agent can read what is left from the JSON
file named by `ARENA_AGENT_BUDGET` (`.aka_agent_budget.json` in its workspace).

**How usage is counted.** Providers report usage per model response. Arena
takes it from the most exact source available:

| Source | Covers | A limit acts |
| --- | --- | --- |
| Model gateway | Every model request of the task, sub-agents and context compaction included | Before the next request |
| Event stream or session file | The responses the CLI writes down while it runs | After the response that crossed it: the session is stopped within about a second |
| Session report | What the CLI reports when a session ends | Between sessions; the record states the overrun |

| Agent | Source |
| --- | --- |
| `claude_code` | Model gateway. Event stream when the gateway is off or the CLI uses Bedrock, Vertex or Foundry |
| `codex` | Session file: Codex appends a `token_count` event with the thread's running total to `$CODEX_HOME/sessions/.../rollout-*-<thread id>.jsonl` after every response. Session report if that file is not found |
| `deepseek_harness` | Model gateway for `protocol: chat-completions`, and for either protocol with `base_url` or `DEEPSEEK_BASE_URL`. Session report otherwise |
| `cursor` | Session report: the CLI talks only to its own service |

**The model gateway** (`src/model_gateway.py`) is a thread of the worker that
listens on `127.0.0.1` for the duration of one agent launch. The launcher gives
the CLI the gateway's address as its provider base URL (`ANTHROPIC_BASE_URL`,
the DeepSeek Harness provider's `baseURL`); the tools and prompts stay the ones
the CLI ships. The gateway forwards each request and response unchanged, apart
from asking the provider for an uncompressed response, reads the usage of
Messages, Responses and chat-completions API responses, and answers further
generation requests with the provider's own error shape (HTTP 400) once a
limit is reached. It holds no
credentials (the CLI's own headers are forwarded), reaches only the endpoints
the launchers registered, is addressed through a random path that only this
task's CLI is given, and writes neither headers, bodies nor query strings:
`.task-sessions/<task_workspace>/model_gateway.jsonl` beside the workspace holds
one line per request with the path, status, model name, usage and timing. A
WebSocket upgrade is answered with 426, so that a CLI that tries one first goes
on over HTTPS. `token_budget.gateway: false` leaves every CLI on its provider's
address and uses the other sources. Codex is not routed through the gateway:
its usage comes from the session file of the thread the launcher started, so
model requests outside that thread are not counted. That file is in the
agent's own home directory; the meter also takes the usage Codex prints when a
turn ends and counts whichever is larger.

The gateway is a meter, not a barrier: the agent's processes hold the
provider's credentials, and a request they send to the provider directly is not
counted. Requests a CLI sends to another endpoint of its own (DeepSeek
Harness's web search, for example) are not counted either.

**Tokenizer differences.** The same text is a different number of tokens for
different models. Limits are meant in reference tokens: reported tokens times
the model's factor in `src/tools/tokenizer_calibration.json`. That table ships
empty, so a run has to set `token_budget.uncalibrated: true`, which counts each
provider's own tokens and records that it did; a run without it is refused
when it starts. Compare token-budget results between model families only with
that in mind.

`task_result.yaml` keeps the evidence under `agent_execution.token_budget`: the
limits, tokens used (reference and as reported), which source counted and where
the limit could act, the limit that ended the search, any overrun, and the
gateway's request counts per model. Compare scores only between runs with the
same budget mode and limits.

## Agent sandbox

An agent runs with its CLI's own sandbox disabled, inside a container that
mounts the whole checkout. Unconfined, it can read and change framework code,
other task packages and other runs' workspaces, including earlier agents'
solutions. The framework therefore confines each agent's process tree with
Linux [Landlock](https://docs.kernel.org/userspace-api/landlock.html) wherever
it can. The run configuration selects the mode:

```yaml
agent:
  template: codex
agent_sandbox: auto   # the default; or landlock, or none
```

| Mode | Behavior |
| --- | --- |
| `auto` (default) | Confine every launch the sandbox supports. Any other launch runs unconfined, and `task_result.yaml` records why. |
| `landlock` | Confine every launch. A run or task the sandbox does not support fails before its workspace is created. |
| `none` | No sandbox. |

The sandbox supports a launch when all of these hold:

- the agent is Claude Code, Codex, Cursor, DeepSeek Harness or the `eval_only`
  agent (whose file installer runs confined). GEAK, Forge and Grok Build are
  not supported;
  the QA auditor is part of the framework and is never confined;
- the task is a single-GPU kernel task. Serving tasks under `tasks/e2e/` need
  the full checkout, and multi-GPU tasks (a `task.yaml` whose `distributed`
  block sets `world_size` to 2 or more) are not supported;
- the run directory is inside the checkout, as it is with a relative
  `workspace_directory_prefix` (the default). Outside it, the agent could reach
  other runs' workspaces and the task-session state;
- the kernel offers Landlock ABI 3 or later (Linux 6.2+) and seccomp does not
  block it. Docker's default seccomp profile allows it;
- HOME does not contain the checkout. The Docker runner gives each worker its
  own HOME under `/tmp`.

The sandbox grants HOME read-write. `make docker-run` and
`make docker-parallel-run` give the agents a private HOME under `/tmp` in each
container: the agents' configuration is mounted read-only and copied into it,
so nothing an agent writes there reaches the host's HOME or outlives the
container. Tasks in the same container share that HOME: all tasks of a serial
run, or the tasks of one parallel worker. An agent launched with a HOME the
runner did not isolate, such as the host's, could leave settings or hooks there
that the agents of later tasks read. In that case the framework logs a warning
and the result records `home_isolated: false`.

A confined agent:

| Can | Cannot |
| --- | --- |
| Read and write its task workspace, its HOME, `/tmp` and `/dev/shm` | Open for reading or writing, list, create, rename or remove anything else in the checkout: `src/`, `tasks/`, other workspaces, `logs/` and other runs |
| Read the frozen baseline workspace and the framework's agent context files | Write the baseline workspace or the framework's task-session state |
| Read and execute everything outside the checkout except `/dev` | Open device nodes other than the terminal, null/random and GPU devices |
| Use the network | |

`/tmp` is the only temporary directory a confined agent can write. A program
that prefers another one has to be told: SQLite creates its temporary files in
`/var/tmp` unless `SQLITE_TMPDIR` or `TMPDIR` names a directory, and fails with
`unable to open database file` when it needs one. The sandbox therefore sets
`TMPDIR` for a confined agent: the caller's directory, as its resolved path, when
the agent can write it, otherwise `/tmp`.

Landlock does not mediate a change of a file's metadata: `chmod` and timestamp
updates are left to the ordinary Linux permissions. On a writable mount a
confined agent can therefore change the mode or the timestamps of a file its
user owns, also in the checkout, although it can neither read nor write that
file.

The framework writes one policy per task launch into the task-session state
directory. Each launcher starts its CLI through `src/agent_sandbox.py`, which
restricts itself, checks that it can no longer read a framework file, records
an attestation and then executes the CLI. Every tool and compiler the agent
starts inherits the restriction. The framework, the final evaluation and the
candidate verifier run outside the sandbox, so measurements are unchanged.

The agent can write `/tmp` and HOME, where the runner keeps the build caches.
A cache key can be computed from the candidate's source, so a compiled artifact
planted under it would be loaded in place of that source. The final evaluation
therefore compiles into new, private cache directories in the task-session
state: Triton, PyTorch extensions, TorchInductor, the Arena HIP kernel cache,
the MIOpen kernel caches, `XDG_CACHE_HOME`, the AITER JIT directory and the
FlyDSL runtime and autotune caches (unset, the AITER and FlyDSL caches default
to HOME), plus `AITER_ROOT_DIR` where the runner sets it. It also sets
`PYTHONPYCACHEPREFIX`, so Python ignores any `__pycache__` bytecode in the
workspace, where the candidate and the evaluation harness are imported from.
This holds with or without the sandbox. The cost is that the final evaluation
compiles as a fresh container does: the candidate, and any AITER module it
imports, is built again, outside the timed region.

`task_result.yaml` records the outcome under `agent_sandbox`. A resumed task
keeps the candidate of its earlier invocations, so the outcome combines every
invocation that launched the agent, including one that was interrupted (its
launch is recorded before the agent starts). One that launched nothing, because
the budget was already spent, does not count. The `status` is:

- `enforced` when every launch of the task was confined and attested the policy;
- `unattested` or `invalid` when a confined launch did not attest it. The
  candidate is then not accepted;
- `mixed` when the agent ran confined in some invocations and unconfined in
  others, for example a run resumed with a different `agent_sandbox` mode;
- `not_applied` with a `reason` when `auto` ran the agent unconfined, and `off`
  when the sandbox was off;
- `not_launched` when no invocation launched the agent.

`landlock` accepts only `enforced` (or `not_launched`); `auto` and `none` judge
an unconfined or `mixed` candidate as without the sandbox. Run summaries and
the CSV report show the status of each task.

When a whole `auto` run cannot be confined, for example on a kernel without
Landlock, `main.py` also prints a note when it starts.

Limits: the network is not restricted. Every GPU render node in the container
stays reachable; as without the sandbox, the GPU is selected through the
visible-device environment variables. With Landlock ABI 6 the agent also
cannot signal processes outside its sandbox.

`/dev/shm` holds POSIX shared memory and semaphores, which `rocm-smi`, Python
`multiprocessing` and PyTorch DataLoader workers use, so the agent shares it
with every other process that uses it. Under the default privileged runner
(`--ipc=host`) it is the host's `/dev/shm`: other containers on the node use it
too, and files left there outlive the run. With `AKA_DOCKER_PRIVILEGED=0` each
container has its own.

In a run that [shares each GPU between agents](parallel-run.md#share-a-gpu-between-agents),
the lease directory's lock files, the host sampler's records and the broker's
event log are outside the sandbox as well. The agent's processes reach only the
broker's socket and the preloaded library.

A directory that contains the checkout or `/dev`, such as `/`, cannot be
listed, although its other entries can be used. Landlock grants a directory's
rights to everything beneath it, so allowing such a listing would also allow
listing the checkout.

## Agent cost records

For every task whose agent was launched, `main.py` writes
`<run_dir>/agent_costs/<task_workspace>.json`, for all agents. The record is
written after the agent returns or fails, and a cost-record error never changes
the task outcome. Each launcher only exposes what its provider reports; the
shared tool `src/tools/agent_cost.py` normalizes it and writes `null` when a
value is not reported. Arena never estimates dollars from tokens.

| Agent | Dollars | Tokens |
| --- | --- | --- |
| `claude_code` | `result.total_cost_usd` | `result.usage` |
| `codex` | `null` (not reported by the CLI) | `turn.completed.usage` |
| `cursor` | `null` (not reported by the CLI) | `result.usage`, when the CLI version emits it |
| `grok_build` | `null` | `result.usage` of the CLI's `stream-json` output |
| `geak` | Claude Agent SDK `ResultMessage.total_cost_usd` | `ResultMessage.usage` |
| `forge` | KernelForge `llm_usage.total_cost_usd`, when `cost_available` is not false | KernelForge `llm_usage` counters |
| `deepseek_harness` | `null` | The `--json` final event's `usage`, when emitted; otherwise `null` |
| `qa_auditor` | `null` | `null` |
| `eval_only` | `null` | `null` |

Main fields:

- `total_cost_usd` and `usage`: totals over every attempt and session, or `null`.
- `cost_status` and `usage_status`: `complete`; `partial` when the total is a
  lower bound (for example, a session stopped at its deadline reported nothing,
  or GEAK work finished after its last SDK result); `not_reported`; or
  `ambiguous` when resumed values cannot be combined safely.
- `attempts`: one entry per launch of the task, including a later
  `--resume-run` attempt, with run settings, agent seconds, any launcher error,
  and each raw provider report (`invocations`).

Resumed sessions are not double counted. Codex token usage and Claude Code
2.1.277 or later dollar totals are running totals for the session, so only the
increase is added. Older Claude Code versions report per process, and those
values are summed. If the Claude Code version cannot be parsed and a session
was resumed, the dollar total is `null` with status `ambiguous`. Token field
names are converted to snake_case but otherwise kept as the provider defines
them. For example, Codex `input_tokens` includes `cached_input_tokens`, while
Claude `input_tokens` excludes cache reads.

## A/B testing and ablation studies

AgentKernelArena is designed to test changes to agent behavior: a model, Model
Context Protocol (MCP) server, skill, prompt strategy, tool integration, memory
strategy, or policy.

Run the same task set twice, once with the capability enabled and once
without, then compare the standardized scores:

```bash
CONFIG_PATH=example_configs/quickstart_claude_mi300.yaml

# Baseline
make docker-run CONFIG="$CONFIG_PATH" RUN_ARGS="--run-suffix baseline"

# With the new capability enabled in the agent configuration
make docker-run CONFIG="$CONFIG_PATH" RUN_ARGS="--run-suffix with_capability"
```

Both runs land in the same workspace directory with distinct run names, so the
[visualization dashboard](visualization.md) can show them side-by-side. Hold
every non-treatment factor constant—including tasks, hardware, environment, and
scoring—and repeat matched trials when agent behavior is stochastic. The
observed deltas estimate the effect of the capability under test.

You can also generate a text comparison directly:

```bash
python3 src/tools/compare_runs.py \
  workspace_MI300_claude_code/run_<timestamp>_baseline \
  workspace_MI300_claude_code/run_<timestamp>_with_capability
```

The resulting `task_result.yaml` files expose compilation, correctness, timing,
speedup, and score fields that an external RL system can consume as reward
signals. AgentKernelArena does not itself update a policy.

## Add a new agent

To integrate a custom agent:

1. Create `agents/<your_agent>/` with a
   `launch_agent(eval_config, task_config_dir, workspace)` function decorated
   with `@register_agent("<your_agent>")`.
2. Add an entry to the `AgentType` enum and an import branch in
   `src/module_registration.py`.
3. Wire the agent into the prompt builder and post-processing handler in
   `src/module_registration.py` if it needs the standard behavior.
4. Add `agent_config.yaml` and document the supported run-level overrides.
   Keep provider, CLI and authentication behavior in the integration, not in
   task files.
5. Add Docker provisioning and preflight support when the integration needs
   another executable or dependency. Registration alone does not install an
   agent or make its host login available in the worker.
6. Add focused tests and run a real task through Docker with the configured
   agent before claiming execution support.

A minimal launcher skeleton is:

```python
# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
from agents import register_agent


@register_agent("your_agent")
def launch_agent(
    eval_config: dict,
    task_config_dir: str,
    workspace: str,
) -> str:
    # Build the task prompt, invoke the agent in the workspace, and return
    # its output. Propagate execution failures; the evaluator owns acceptance.
    raise NotImplementedError("Implement the agent invocation")
```

Use [the registry](https://github.com/AMD-AGI/AgentKernelArena/blob/main/src/module_registration.py) and a nearby launcher as
the interface reference. Follow [CONTRIBUTING.md](https://github.com/AMD-AGI/AgentKernelArena/blob/main/CONTRIBUTING.md) for
architecture boundaries, regression checks and publication requirements.
