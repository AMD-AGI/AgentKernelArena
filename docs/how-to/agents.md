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
| `grok_build` | Grok Build CLI (`grok`), the newer client of the same product. One session per task; no `limits` budget, agent sandbox or GPU sharing yet ([what was verified](../reference/agent-model-defaults.md#grok-build)) |
| `claude_code` | Anthropic Claude Code CLI |
| `codex` | Codex CLI |
| `deepseek_harness` | DeepSeek Harness headless CLI ([setup](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/deepseek_harness/README.md)) |
| `qwen_code` | Qwen Code headless CLI against a Chat Completions endpoint that serves a Qwen model, such as a server of your own ([setup](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/qwen_code/README.md)) |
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

Qwen Code supports config-selected checks and explicit `AGENTS=qwen_code`.
Install its pinned CLI, export `QWEN_BASE_URL` with the Chat Completions
endpoint of the model (and `QWEN_API_KEY` where the endpoint asks for a key; a
server of your own needs none), and select the `quickstart_qwen_code_mi355x`
example configuration. There is no default endpoint: the run's `agent.base_url`
or `QWEN_BASE_URL` must name it. Its preflight checks the version and reports
whether an endpoint and a key are set, without contacting the endpoint. Each
task uses a fresh CLI home and the standard Arena evaluator. It uses
`reasoning_effort` as well. See
[the integration guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/qwen_code/README.md) for model,
endpoint, reasoning, Docker, and session-isolation details.

## Agent logins in a run

Every container of a run (the preflight, each worker, post-processing) gets a
private `HOME`, and every task's agent a new one inside it. The selected CLI's
login files are mounted read-only and copied into each of them; see
[What a task gets from the host](#what-a-task-gets-from-the-host). Nothing a CLI
writes there reaches the host or the next task. A login that a CLI renews
during a task therefore ends with that task: the host's files, the other
workers and the same worker's later tasks all start from what the container was
given when it started.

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
  that share one stored login on one machine. Containers and tasks hold
  separate copies, and the provider does not say what a renewal in one copy
  does to the others. This was not tested here.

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

## What a task gets from the host

An agent starts every task without the records of what the CLI did before: not
on the host, and not in an earlier task of the run. What it does get from the
host is the CLI's login and the CLI's configuration files, whole. Three things
ensure that, and none of them is a run option.

**Only the login and configuration files enter a container.** For `make docker-run`,
`make docker-parallel-run`, the Slurm targets, the quality loop and
`make docker-check-agents`, the runner mounts these files read-only, one mount
per file, and copies them into the private `HOME`. The CLI's state directory
itself is never mounted:

| CLI | Taken from the host | Stays on the host |
| --- | --- | --- |
| Claude Code | `.credentials.json` and `settings.json` of `~/.claude`; `~/.claude.json` reduced to its login and first-run settings | Everything else in `~/.claude`: sessions, prompt history, memory, `CLAUDE.md`, skills, plugins and commands. The rest of `~/.claude.json`: the projects the CLI was started in with their sessions and permissions, usage counters and caches |
| Codex | `auth.json` and `config.toml` of `~/.codex` | Sessions, prompt history, memories, `AGENTS.md`, state databases and logs |
| Cursor Agent | `~/.cursor/cli-config.json` and `~/.config/cursor/auth.json` | Chats, prompt history and per-project records |
| Grok Build | `auth.json` and `config.toml` of `~/.grok` | Sessions, memory and logs |
| DeepSeek Harness, Qwen Code | Nothing: the credentials come from the environment, and each launch creates its own `DSH_HOME` or `QWEN_HOME` | `~/.dsh` and `~/.qwen` |

`AKA_CLAUDE_AUTH_DIR` and `AKA_CODEX_AUTH_DIR` name another directory to take
the same files from. The kept keys of `~/.claude.json` are listed in
`agents/claude_code/login_state.py`, which the runner runs with the host's
`python3`; the reduced copy lives in a directory of the runner's own for as long
as its container runs. Nothing in a host directory is changed or removed.

A login that needs more than these files fails loudly. The runner stops before
any container starts when the Codex directory holds neither `auth.json` nor
`config.toml`, or Cursor's `auth.json` is missing. It does not look for
`auth.json` in particular: a Codex directory with `config.toml` alone passes,
and the missing login shows only in the container, to `codex login status` in
the agent check and to a task's sessions.
A Claude Code login is checked in the container, where `claude is not logged in`
ends the agent check; a `~/.claude.json` that cannot be reduced (no `python3` on
the host, or not a JSON object) is left out with a warning. The runner never
falls back to mounting a directory. `make docker-check-agents` starts its
container with the same files and a private `HOME`, so it shows what a run will
find; `AGENT_HOME_ISOLATION=0` makes it check the host's state in place instead.

Two consequences for a host that is also used interactively:

- Instruction files, skills, plugins and commands of the host user do not reach
  a run. Neither does a script that a configuration file names inside the state
  directory, such as an `apiKeyHelper`.
- The configuration files are copied whole and are not filtered: `settings.json`
  for Claude Code, `config.toml` for Codex and Grok Build, `cli-config.json`
  for Cursor Agent. Hooks, MCP servers, environment entries and model settings
  in them reach every task and apply to it, and Codex's `config.toml` names the
  directories the user marked as trusted. Keep these files minimal on a host
  that runs benchmarks, or point `AKA_CLAUDE_AUTH_DIR` and `AKA_CODEX_AUTH_DIR`
  at a directory that holds the login file alone.

**Every task starts in a new `HOME`.** The tasks of a container run one after
another, and an agent CLI keeps its sessions, prompt history and memory in
`HOME`. Before each agent launch the framework therefore creates a new
directory inside the container's `HOME`, fills it with the same login and
configuration files, and makes it the agent's `HOME`. Its `.codex` directory is
the launch's `CODEX_HOME`, also in a container that was started with a Codex
home at another place: the launch never uses that directory, which all tasks of
the container would share. It takes the `auth.json` and `config.toml` found
there, in place of the ones from the host, and nothing else; a file of that
name that is a symbolic link fails the task instead of being followed. The new
`HOME` is removed when the
launch is over and the processes the agent left running are stopped. A `HOME`
that cannot be created fails the task before its agent starts. Three limits
remain: `/tmp` and `/dev/shm` are shared by the tasks of a container, so a file
an agent leaves there on purpose is still there for the next one; the QA
auditor runs in the container's `HOME`; and a run outside the Docker runner
uses the user's `HOME` as it is (see [Agent sandbox](#agent-sandbox)).

**The CLI's memory is switched off in every launch.** Each launcher sets its
CLI's own switch unconditionally:

| CLI | Switch | Where the switch is documented |
| --- | --- | --- |
| Claude Code | `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1` in the CLI's environment | [Claude Code memory](https://code.claude.com/docs/en/memory) |
| Codex | `-c features.memories=false` | `codex features list` names the `memories` feature and shows the effect of the override |
| Grok Build | `--no-memory` | The CLI's `--help` and installed user guide |
| Qwen Code | `memory.enableManagedAutoMemory`, `memory.enableManagedAutoDream` and `memory.enableAutoSkill` set to `false` in the settings of the launch's own `QWEN_HOME` | The settings schema of the pinned CLI version; see the [integration guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/qwen_code/README.md) |
| DeepSeek Harness | None exists: its headless profile loads no memory plugin, and its session records go to the launch's own `DSH_HOME` | `dsh --profile headless --dump-default-config` |
| Cursor Agent | None found: `cursor-agent --help` lists no option for it, and no setting for it is documented. Isolation rests on the new `HOME` alone, and what the service keeps for the account is outside the framework's control | `cursor-agent --help` |

**The CLI's web tools are switched off where the CLI has a switch.** A task is
solved from its workspace and the task's runtime, and the task prompt says so:
no web search, no downloads, no looking for an existing implementation of the
operator outside the workspace (`src/task_prompt.py`). Three launchers also take
their CLI's own search and fetch tools away, in every launch:

| CLI | Switch |
| --- | --- |
| Claude Code | `--disallowedTools WebSearch,WebFetch` |
| Codex | `-c web_search="disabled"` |
| Qwen Code | `tools.exclude` with `web_fetch` and `web_search` in the settings of the launch's own `QWEN_HOME` |
| Cursor Agent, DeepSeek Harness | None found in the CLI's options or settings: the prompt rule alone applies |
| Grok Build | The launcher sets none; its options were not examined for one |

These switches are not a network barrier. The worker container keeps its
network, which the CLI needs to reach its model, so a command the agent runs
in its shell can still reach the network; only the prompt tells it not to.

## Agent budgets

Cursor, Claude Code, Codex, DeepSeek Harness and Qwen Code accept
`agent.budget_mode` (Grok Build runs with `iterations` only):

| `budget_mode` | Behavior |
| --- | --- |
| `iterations` (default) | One agent session. The prompt asks for up to `max_iterations` versions, and `timeout_seconds` is the session's hard limit. |
| `limits` | No iteration count. The agent works until it ends its session, which ends the run, or until it reaches a limit: agent time (`timeout_seconds`) or model output (`token_budget.output_tokens`). A run that names no limit gets the benchmark's standard ones, which are the same for every agent and model. |

```yaml
agent:
  template: claude_code
  model: <model id>
  budget_mode: limits
  # Optional: both default to the standard limits.
  timeout_seconds: 28800          # agent time
  token_budget:
    output_tokens: 5000000        # model output, reasoning included
    context_tokens: 400000000     # optional: input the model processed, cache reads
                                  # and writes included, summed over all requests
    gpu_seconds: 3600             # optional: needs a gpu_sharing section
```

In a `limits` run `timeout_seconds` is a positive whole number of seconds; any
other value fails when the run starts.

**The standard limits** are in `src/tools/agent_time_budget.py`: 8 hours of agent
time for a kernel task (`STANDARD_TIMEOUT_SECONDS`) and 5 million output tokens
(`STANDARD_OUTPUT_TOKENS`). Time is the limit a search is expected to reach.
The token limit is a safety limit: it ends a run that generates without end and
is set high enough to leave every ordinary run alone. A run with a wall-time
[`budget`](e2e-kernel-tasks.md) section, which a whole-model task needs, keeps
both limits: agent time counts as described below, and no session runs past the
wall time left for the search. The agent is told the smaller of the two.
Scores are comparable only between runs with the same budget mode and
limits; [the methodology](../reference/benchmark-methodology.md#agent-budget-protocol)
explains how the limits were chosen.

**What counts as agent time.** The clock starts when the first session starts,
after the framework's setup and baseline measurement, and stops when the last
session ends, before the final evaluation. It counts the model's generation and
the commands the agent runs, and with them the time a CLI loses to model
requests that fail or are rate-limited and to its own waits before it tries
again. That holds for every agent: Arena sees those waits only for the CLIs
that go through the [model gateway](#how-model-usage-is-counted), and taking
them out for some agents would give those a longer clock. The gateway reports
them (`retry_wait_seconds`). The clock does not count:

- time in which the agent's commands queue for a GPU, in a run that
  [shares each GPU between agents](parallel-run.md#share-a-gpu-between-agents),
  and no model response is being generated for the agent. An agent that waits
  for its command gets the wait back. An agent whose CLI started the command in
  the background goes on working, and that time is counted like any other.
  Arena knows that a response is being generated from the
  [model gateway](#how-model-usage-is-counted) for Claude Code, DeepSeek Harness
  and Qwen Code, from the session files for Codex, and from the event stream for
  Cursor and for a Claude Code that does not go through the gateway; it looks
  twice a second. A request that a CLI process left behind when it ended is not
  a response being generated. A DeepSeek Harness launch that goes through no
  gateway (the task's is off and no `api_key_header` is set, or its endpoint is
  not known) has no such source, and all of its queue time is taken out. A
  command of the agent that needs no GPU and runs while another one queues is
  not seen, so that part of a wait is not counted;
- Arena's own pause before it continues a session that ended in an error. It is
  the same for every agent.

In `iterations` mode the first of these also moves the session's hard limit
out. Nothing tells Arena when a response is being generated in that mode: the
Claude Code and Qwen Code launchers still read their event streams there, but
only for the usage. So all of the queue time is taken out.

**Who ends the run.** A session that ends normally with the agent's stop report
written is the agent's decision to stop, and it is final: Arena does not send
it back to work, whatever is left of the limits. A limit ends the run by
stopping the session. Either way Arena evaluates the files at the declared
paths, and neither is an agent failure. Only a report written in the session
that ended counts: Arena removes the report before every session it continues,
and it reads only a regular file of the agent's own at that path. A report of
an earlier session that could not be removed and is still there at the end is
not recorded as the reason of the last session (`stop_report` is `null`).

A session that ends normally without the stop report is not taken as that
decision. A model can end its turn by accident, by describing its next step
and making no tool call, and the CLI reports such an end like any other. Arena
continues the same provider session, without a pause, with a prompt that says
the run has not ended and asks the agent to go on or, if it is done, to write
the report. A run is asked this way at most twice. The third end without the
report is taken as the agent's, and so is an earlier one when fewer than 10
minutes are left, when the session reported no session ID, or after 20
sessions: `stop_reason` is `agent_stopped` and `stop_report` is `null`. The
count runs over the whole run and does not start again, so that an agent that
has decided to stop is not pushed on by repeated prompts.

A session that ends in an error (a nonzero exit or a failed result, for example
after a model API failure) is not the agent's decision: Arena continues the
same provider session with a prompt that says what happened and what is left,
after a pause of 30 seconds that doubles up to 5 minutes. It gives up after
six failures in a row (a session that ran for 5 minutes starts the count
again; the pauses add up to twelve and a half minutes, enough to outlast a
provider's rate-limit or overload period), when fewer than 10 minutes are
left, when the failed session reported
no session ID, or after 20 sessions; the run then counts as an agent failure
and the files are still evaluated. When a response counted during the pause
uses up a token limit, no further session is started and the run ends at that
limit.

**What the agent is told.** The prompt gains a "Budget" section
(`src/prompts/agent_budget.py`): the limits and what they count, that this is
the agent's only run and nobody replies during it, that the score does not
depend on how much of the limits it uses, that it may run the task's checks
whenever it likes, and that a turn ended without the stop report is continued
at most twice. Three files in the workspace carry the rest:

| Variable | File | Purpose |
| --- | --- | --- |
| `ARENA_AGENT_BUDGET` | `.aka_agent_budget.json` | Written by Arena: limit, use and remainder of agent time and tokens. Refreshed whenever the meter learns of model usage and, for schema-v3 tasks, every 15 seconds |
| `ARENA_STOP_REPORT` | `.aka_stop_report.txt` | Written by the agent before it stops: a first line with one of `target_reached`, `no_more_ideas`, `budget`, `blocked`, `other`, then one or two sentences |
| `ARENA_EVAL_JOURNAL` | `.aka_eval_journal.jsonl` | Written by the task's evaluator: one line per compile, correctness or performance action the agent runs (schema-v3 tasks) |

**The agent's own evaluations.** The agent may measure as often as it likes;
only the framework's final evaluation is scored. Arena keeps its own copy of
the journal outside the agent's reach
(`.task-sessions/<task_workspace>/agent_evaluations.jsonl`): each action with
the framework's clock, the agent time and tokens used at that moment, the
digests of the candidate sources and, for a passing performance action, the
speedup and roofline progress its times correspond to against the baseline
measured at task validation. The speedup is computed as the final evaluation
computes it: the geometric mean over the cases, or the ratio of the weighted
total times for a task with case weights. These are the points of the run's
score-against-budget curve, on a time axis and on an output-token axis. A
resumed task goes on in the same record.

**Candidate snapshots.** The agent's own measurements are the candidate alone
against a stored baseline time, at moments the agent chose. For scores at fixed
budgets, Arena also copies the files at the task's editable paths when the
agent clock passes 0.5, 1, 2, 3, 4, 5, 6 and 7 hours
(`src/tools/agent_snapshots.py`, `limits` mode). The copies go to
`.task-sessions/<task_workspace>/snapshots/t<seconds>/<task id>/`, outside the
workspace, with an `index.json` that states for each mark its status, the agent
time and tokens used and the digest of every file, and the agent time at which
the task's search ended (`ended_s`; a search that was cut off has none). Taking
a copy reads a few source files and does not pause the agent, and a copy that
cannot be made is recorded as `failed` and does not fail the task.

Only a mark with the status `copied` is a snapshot to score: every file at the
editable paths, read while none of them changed. A copy during which a file
changed is made again, up to three times, and is `unstable` if the files never
hold still. A copy that lacks something is `incomplete` and names what it
lacks: symbolic links are not followed, a directory or file that cannot be
read and a file above 8 MiB are left out, and an editable path without a file
cannot be replayed, because `eval_only` keeps the task's starting files there.
A mark the run passed with no copy taken within a minute, for example because
the worker was interrupted there, is `missed`.

A snapshot is scored like any other candidate, by the framework's evaluation in
a run of its own. Collect one mark of every task of a run:

```bash
python3 -m src.tools.agent_snapshots <run directory> 7200 <snapshot directory>
```

The command checks every copy against the digests in its index, copies the
ones that match and writes a manifest, `<snapshot directory>/collect.json`,
which it also prints. The manifest's `evaluate` list names the tasks whose
snapshot is in the directory (the `copied` tasks). Evaluate exactly those tasks
with the `eval_only` agent, with the original run's `target_language`:

```yaml
agent:
  template: eval_only
  source_dir: <snapshot directory>

tasks:   # the manifest's `evaluate` list, not the run's task list
  - <task id>
```

A task outside that list has no directory there: `eval_only` would fail for it
and the framework would score its starting files. For the same reason a
replayed result counts only when its `agent_execution.status` is `COMPLETED`.

The manifest puts every other task the run launched, which is every task with
a state directory under `.task-sessions/`, in one list. An `ended_earlier`
task's search ended before the mark and the task has its completion record
(`completion.json`): its score at that budget is its final result in the
original run. `missed`, `incomplete`, `unstable`, `failed`, `unfinished` and
`no_index` tasks have no score at that mark. `unfinished` means that no end of
the search is on record, or that the search ended and the task has no
completion record, because the task is still running or was cut off.
`no_index` means that the state directory holds no snapshot index: the agent
was not launched or the run was not in `limits` mode, or the index was lost.
Each task's entry under `tasks` says whether it has its completion record
(`completed`). A state directory whose index cannot be read, or that has
neither an index nor a session record, is listed as `unreadable`.

To continue a failed session, `limits` mode keeps the provider's session state:
Claude Code runs with `--session-id` instead of `--no-session-persistence`, and
Codex runs without `--ephemeral`. Those CLIs write state to their own home
directories. Codex resumes a thread only with the state databases of the
session that created it, and a [confined agent](#agent-sandbox) may be unable
to create them. Their location (`sqlite_home`) comes from the operator's Codex
configuration, and creating them needs a temporary file, which SQLite puts in
`/var/tmp` unless `SQLITE_TMPDIR` or `TMPDIR` names another directory. The
launcher therefore gives every session of one launch a private directory under
the agent's temporary directory for both, and removes it afterwards.
DeepSeek Harness keeps one isolated `DSH_HOME` per task launch and passes the
opening JSON event's session ID through `--session-id` on a continuation, with
separate prompt/stdout/stderr artifacts per session; a later task retry gets a
fresh home. A failed adoption never falls back to a new conversation.
Qwen Code keeps one isolated `QWEN_HOME` per task launch in the same way and
passes the session ID of its output through `--resume` on a continuation.
The shared loop is `src/tools/agent_time_budget.py`, and each CLI's resume
arguments and output parsing stay in its `agents/<agent_name>/launch_agent.py`.
Other agents reject `budget_mode: limits` when the run starts; GEAK and Forge
use their own budget settings.

A `--resume-run` attempt runs the tasks that were not finished. A task whose
final evaluation completed is complete, whatever ended its search, an
`agent_error` included: to give such a task another search, run it in a new
run. An unfinished task continues from what it has used: its agent time, its
tokens and its count of sessions, so the bounds above hold over all attempts,
and a task that has started all of its sessions gets no further one. A search
that had ended, by the agent's decision or at a limit, is not started again:
the task goes to its final evaluation, and its result keeps the record of the
attempt that ended the search (`recorded_by`). A search that an error or the
interruption cut off is continued with what is left, and the count of failures
in a row starts again. Changing a task's budget mode, its token limits or its
time limit on resume is an error of the run's configuration, found before the
run's wall-time budget is looked at: nothing of the task is launched or
evaluated, it stays as it was, and it can be resumed with the limits it
started with. A task that is evaluated again gives up its completion record
when that evaluation begins and gets a new one when it is finalized, so an
evaluation that is cut off leaves the task unfinished.

`gpu_seconds` works differently from the other limits: the
[lease broker](parallel-run.md#share-a-gpu-between-agents) stops the agent's
GPU processes and refuses new ones, and the agent goes on without the GPU.

### How model usage is counted

Every task has a meter, in both budget modes; in `limits` mode it also enforces
the token limits. Providers report usage per model response. Arena takes it
from the most exact source available:

| Source | Covers | A limit acts |
| --- | --- | --- |
| Model gateway | Every model request of the task, sub-agents and context compaction included | Before the next request |
| Event stream or session file | The responses the CLI writes down while it runs | After the response that crossed it: the session is stopped within about a second |
| Session report | What the CLI reports when a session ends | When the session ends; the record states the overrun |

A session that Arena stops at the time limit ends without its session report.
For an agent that has only this source, the tokens of that session are missing
from the record: `tokens.session_reports` is smaller than the number of
`sessions`, and `tokens.feed` is `null` when no session reported. Read such a
record as "tokens unknown", not as zero, and read a record whose
`tokens.sessions_without_usage` is above 0 the same way: its total leaves those
sessions out. The run reports do: the summary says that the output tokens are
unknown, `overall_summary.csv` shows `N/A`, and the token columns of
`agent_evaluation_points.csv` are empty for every point of such a task.

The same holds for a session that ends in an error before the CLI reported its
use, and Arena continues such a session. A CLI that reports use only when a
session ends (Cursor Agent, and DeepSeek Harness where the task's gateway does
not count its requests) can therefore go on working with nothing counted yet: for
these, the output-token limit is enforced only as far as the CLI reported.
`tokens.feed` says where the numbers of a record came from: `gateway`, `stream`
(event stream or session files) or `report`. The sources see the same responses,
so their counts are not added up: the largest count stands, and a count never
goes back. Where another source has counted more than the gateway, for responses
that did not pass through it, `tokens.beyond_gateway` states the difference.

| Agent | Source in `limits` mode |
| --- | --- |
| `claude_code` | Model gateway. Event stream when the gateway is off or the CLI uses Bedrock, Vertex or Foundry |
| `codex` | Session files: every Codex thread, the agents a thread starts included, appends a `token_count` event with its running total to `$CODEX_HOME/sessions/.../rollout-*-<thread id>.jsonl` after every response. Session report if no file is found |
| `deepseek_harness` | Model gateway for `protocol: chat-completions`, and for either protocol with `base_url` or `DEEPSEEK_BASE_URL`. Session report otherwise |
| `qwen_code` | Model gateway. Event stream when the gateway is off |
| `cursor` | Session report: the CLI talks only to its own service |

In `iterations` mode the meter only counts, and no task gets a metering
gateway. It takes each launcher's session report, and for Claude Code and Qwen
Code also the responses of the event stream, which their launchers read with
the meter in both modes (`tokens.feed` is then `stream`).

**Units.** Tokens are counted as each provider reports them, reasoning tokens
as output. The same text is a different number of tokens for different models;
the standard limit is not converted between tokenizers.

**The model gateway** (`src/model_gateway.py`) is a thread of the worker that
listens on `127.0.0.1` for the duration of one agent launch. The launcher gives
the CLI the gateway's address as its provider base URL (`ANTHROPIC_BASE_URL`,
the DeepSeek Harness or Qwen Code provider's base URL); the tools and prompts
stay the ones the CLI ships. The gateway forwards each request and response
unchanged, apart from asking the provider for an uncompressed response and from
a launcher's own rule for a request its endpoint would refuse (Qwen Code's
[requests beside the
conversation](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/qwen_code/README.md#reasoning-effort)),
reads the usage of Messages, Responses and chat-completions API responses, and
answers further generation requests with the provider's own error shape (HTTP
400) once a limit is reached. It holds no credentials (the CLI's own headers
are forwarded), reaches only the endpoints the launchers registered, is
addressed through a random path that only this task's CLI is given, and writes
neither headers, bodies nor query strings:
`.task-sessions/<task_workspace>/model_gateway.jsonl` beside the workspace
holds one line per request with the path, status, model name, usage and timing.
A WebSocket upgrade is answered with 426, so that a CLI that tries one first
goes on over HTTPS. `token_budget.gateway: false` switches the task's metering
gateway off: no request is counted or refused, and the meter uses the other
sources. It does not take every CLI off a gateway. Claude Code then talks to
its provider's address, and so does DeepSeek Harness without `api_key_header`.
Qwen Code always goes through a gateway of its own launch, and DeepSeek Harness
does with `api_key_header`: that gateway only forwards, and in a `limits` run
it still tells Arena when a response is being generated. Codex is not routed
through the gateway: its usage comes from the session files that Codex writes
during the launch, one per thread. The launcher counts what every file under
`$CODEX_HOME/sessions` gains while it runs: every launch has a [Codex home of
its own](#what-a-task-gets-from-the-host), so that is the thread the launcher
started and the agents that thread started. Model requests that leave no
session file are not counted. The files are in the agent's own home directory;
the launcher reads regular files only (a link or a FIFO under such a name is
ignored), at most 8 MiB of a file per look, and skips a line longer than 1 MiB
with a warning. The meter also takes the usage Codex prints when a turn ends,
which covers the first thread only, and counts whichever is larger.

An endpoint that takes the API key under a header name of its own, as some
company gateways do, is reached with the launcher's `api_key_header` setting:
the gateway then sends the key the CLI put in `Authorization: Bearer`,
`x-api-key` or `api-key` under that name instead. A launcher with this setting
starts a gateway for its own launch in `iterations` mode as well.

The gateway is a meter, not a barrier: the agent's processes hold the
provider's credentials, and a request they send to the provider directly is not
counted. Requests a CLI sends to another endpoint of its own (DeepSeek
Harness's web search, for example) are not counted either.

### Budget records

`task_result.yaml` keeps the evidence under `agent_execution.budget`:

| Key | Content |
| --- | --- |
| `mode` | The budget mode |
| `stop_reason` | `agent_stopped`, `time_limit`, `output_token_limit`, `context_token_limit` or `agent_error` |
| `stop_report` | The agent's own reason: `category` and `text`, or `null` without a report |
| `time` | `limit_s` (the limit the run configures, the same for every task), `effective_limit_s` (what this task's sessions got: smaller where the run's wall-time budget left less), `used_s` (agent time), `earlier_invocations_s` (the part of it that earlier attempts of a resumed task used) and `credited_s`: the seconds not counted, as `gpu_queue` and `session_pauses`. In a run that shares GPUs, `gpu_queue` splits the queue time: `queued_s` in all, `credited_s` not counted, `counted_s` in which a model response was being generated, and `signals`, the sources that reported a response at least once (`model_gateway`, `codex_session_files`, `cursor_event_stream`, `claude_event_stream`). With no signal all queue time is credited |
| `tokens` | The limits, tokens used, which source counted and where a limit could act, refused requests and any overrun. `sessions_without_usage` counts sessions whose tokens are not in the total: the CLI reports its use only at the end of a session, and the session ended without that report |
| `gateway` | The gateway's request counts per model, failed requests (`retried_generation_requests`), responses the provider ended before they were complete (`cut_responses`) and the time lost to both. `retry_wait_seconds` is wall time: the length of the stretches in which a request that failed was under way or the CLI was waiting to ask again, up to its next request, for at most 10 minutes after a failure and not beyond the end of its session. Requests that fail side by side count once, so the number never exceeds the time that passed; it is part of agent time, not a credit. `failed_request_seconds` adds up the durations of the failed requests alone, each one whole, and can be larger. `null` when no CLI went through the task's gateway |
| `sessions` | Exit code, duration and session ID of each session |
| `unreported_stops` | How many sessions of the task ended normally without the stop report, earlier attempts of a resumed task included; the first two are continued |
| `recorded_by` | Only in a resumed attempt that started no session because the search had ended: the agent record of the attempt that ended it, whose budget record this is. `agent_execution.search_ended_earlier` is `true` then |
| `snapshots` | The candidate snapshots: `directory`, and the marks (seconds of agent time) by outcome: `copied`, `incomplete`, `unstable`, `missed` and `failed`; `null` outside `limits` mode |
| `evaluations` | Summary of the agent's own evaluations over the whole task, earlier attempts of a resumed task included: counts per action, and the best and last measured speedup, progress and score with the agent time and output tokens at which they were measured |

Run reports state why each search ended and what it used
(`overall_report.txt`, and the `Stop Reason`, `Stop Report`, `Agent Time (s)`
and `Output Tokens` columns of `overall_summary.csv`). A run with budget
records also gets `reports/agent_budget.json`, the records of all tasks, and
`reports/agent_evaluation_points.csv`: per task, the agent's own passing
performance measurements and the framework's final evaluation, each with the
agent time and tokens used at that point.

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

- the agent is Claude Code, Codex, Cursor, DeepSeek Harness, Qwen Code or the
  `eval_only` agent (whose file installer runs confined). GEAK, Forge and Grok Build are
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
container, and every agent launch of a task a new directory inside it: the
agents' login files are mounted read-only and copied into it, so nothing an
agent writes there reaches the host's HOME, the next task or the next run
([What a task gets from the host](#what-a-task-gets-from-the-host)). An agent
launched with a HOME the runner did not isolate, such as the host's, could leave
settings or hooks there that the agents of later tasks read, and finds there
what earlier agents left. In that case the framework logs a warning and the
result records `home_isolated: false`.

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
| `qwen_code` | `null` | `result.usage` of the CLI's `stream-json` output, the session's running total; for a session stopped before its result, the usage of the responses in its output, as a lower bound |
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

The comparison says when the two runs differ in scoring method, in the
[roofline version](add-task.md#rooflinejson) a task of both runs was scored
against, in the budget their agents searched under (mode, agent time limit,
output-token limit, compared within each measurement group), or in the package
a task of both runs came from (its instructions, inputs, checks and
tolerances, by the digest the run report lists). Where the methods or roofline
versions differ it does not mark the score difference as better or worse, nor
where a report names no version for a task it scored by roofline progress.
Where the budgets differ, a task is in one run only, or a task of both runs
did not run in the same target languages from the same package in both (or a
report names no package for it), it marks no line, the speedups, pass rates
and per-type breakdown included: every line is a sum or a rate over all
results of a run. The same holds where a result of both runs was checked by
another harness policy (the candidate source rules in force when its session
began, read from the session record; a session resumed under a later framework
is checked by that one's rules and still lists the earlier policy), or no
record names it. The numbers of
both runs are still printed. A report from before the versions, packages and
policies were recorded lists none of them; post-process that run again to
record them. That reads the run's own records: it never makes an earlier
run's results count as checked by today's rules.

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
