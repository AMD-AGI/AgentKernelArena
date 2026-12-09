# CLI agent defaults and verification

Verified on **2026-12-07**, using the installed Linux x86-64 CLIs and the
authenticated accounts available to the maintainer; the Claude Code default was
changed and checked again on **2026-12-08**. This is a dated verification
record, not a promise that every account or provider has the same model access.
The executable defaults remain in each agent's `agent_config.yaml`; when this
page and a configuration file disagree, the file is what runs.

## Defaults and model evidence

| Integration | Selected model | Effort | CLI tested | Evidence |
| --- | --- | --- | --- | --- |
| [Codex](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/codex/agent_config.yaml) | `gpt-6.2-astra` | `xhigh` | `codex-cli 0.174.0` | The CLI's model catalog (`codex debug models`); a session and a resumed session through the launcher's argv in the Docker worker environment |
| [Claude Code](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/claude_code/agent_config.yaml) | `claude-opus-5-5` | `max` | `2.1.337` | Official model configuration documentation; a session and a resumed session through the launcher's argv, both reporting this exact model |
| [Cursor](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/cursor/agent_config.yaml) | `composer-2.5` | Model-defined | `2026.09.10-fd3934a` | Carried over from the 2026-09-15 record; still the latest Composer release in the vendor's model list; not re-verified by a live call (see below) |

Codex moves from `gpt-6-astra` to `gpt-6.2-astra` and keeps `xhigh`. The CLI's
catalog describes the new model as the most capable one for complex coding and
lists the earlier default as the previous generation. It offers `low`, `medium`,
`high`, `xhigh`, `max`, and `ultra` for this model; `xhigh` is not the maximum,
and the catalog's own default effort for it is `low`. This integration uses the
CLI's `model_reasoning_effort` setting, not a nonexistent `--effort` flag.
[Models](https://learn.chatgpt.com/docs/models).

Claude Code uses Opus 5.5 and keeps `max`, the highest effort the CLI accepts.
The default was Fable 5.2 until 2026-12-08; that model stays selectable with a
run-level override and needs Claude Code 2.1.321 or later. The integration must
not silently fall back to another model if access is unavailable.
Provider-managed content fallback can still occur; inspect the returned
`modelUsage` and transcript for the actual models used. For budgeted
experiments, use a run-level override and, if desired, `max_budget_usd`.
[Claude model configuration](https://code.claude.com/docs/en/model-config).

Cursor keeps its Composer default, still the latest Composer release in the
vendor's model list on 2026-12-08. It could not be re-verified by a live call:
the CLI's status command reported a login where the checks ran, but
`cursor-agent models` and a session both ended with `Authentication required`,
on the host as well as in the worker environment. The vendor's list also names
newer models of its own, but the documentation's model marketing names are not
necessarily CLI IDs. Use the installed CLI's account-specific
`cursor-agent models` listing to select IDs; do not assume that an ID another
provider's CLI accepts is accepted by Cursor.
[Models](https://docs.grok.com/build/agents-window/models-and-pricing).

The product was renamed Grok Build on 2026-11-30. Its documentation describes a
newer command-line client whose options differ from the ones this launcher
passes, and the `cursor.com/docs/cli` pages cited by the earlier revision of
this record now lead there. The launcher targets the `cursor-agent` command at
the version in the table, and the installed CLI's `--help` is the reference for
the options it uses; moving to the newer client is a port with its own
qualification.

DeepSeek Harness pins its CLI version and documents its model and provider
settings in the
[DeepSeek guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/deepseek_harness/README.md).
It was not re-verified for this record: the pinned version was not installed
where the checks ran. Newer releases of that CLI change its configuration format,
so moving the pin needs its own qualification.

## Run-level overrides

The three launchers read known settings from the run config's `agent` mapping,
with precedence over their agent-local defaults:

```yaml
agent:
  template: codex
  model: gpt-6.2-sol
  effort: medium
  timeout_seconds: 3600
  max_iterations: 3
```

`model`, `timeout_seconds`, `max_iterations`, and `python_path` apply to all
three integrations. `effort` applies to Codex and Claude. Claude additionally
accepts an optional positive finite `max_budget_usd`, forwarded to its print-mode
CLI. This limit is not a run-wide cap across multiple tasks; in the `time` and
`tokens` budget modes it applies to each resumed process separately.
`max_iterations` is prompt guidance, not a CLI-enforced turn limit.
`budget_mode` (`iterations` by default, `time`, or `tokens`) applies to all
three; see
[Iteration and time budgets](../how-to/agents.md#iteration-and-time-budgets)
and [Token budgets](../how-to/agents.md#token-budgets).
An explicit `model: null` omits the model argument and delegates selection to
the CLI; omitting the field uses Arena's checked-in default. Explicit
`effort: null` similarly omits that flag.

DeepSeek Harness also supports `budget_mode`, with its own model/provider
settings described in its guide.

All three CLI prompts also expose the resolved per-invocation time budget and
ask the agent to retain its best implementation at the declared delivery paths,
allow time for its required checks, and finish within that budget. This is
guidance, not a guarantee of timely delivery. The subprocess timeout still
applies independently, and Arena still checks the files actually delivered.
An agent timeout and a passing retained candidate are recorded separately;
scratch experiments alone are not a delivered implementation.

```yaml
agent:
  template: claude_code
  model: claude-fable-5-2
  effort: high
  max_budget_usd: 5
```

Cursor has no standalone effort flag. Select an effort variant returned by
the account's model list:

```yaml
agent:
  template: cursor
  model: <variant id from cursor-agent models>
```

An `agent.effort` setting for Cursor raises a configuration error instead of
being silently ignored. Arena forwards a model ID literally, including the
bracket syntax the CLI help advertises; its acceptance depends on the
CLI/backend model catalog. Do not construct IDs from marketing names.
`composer-2.5` does not acquire an effort knob merely because other models
support one.

These are **run settings**. Tasks must not name a particular agent, provider,
model, or authentication mechanism. Task schema and evaluation commands remain
owned by the shared framework and the
[task contract](../how-to/add-task.md).

## Invocation and failure contract

The launchers use these invocation forms. Codex and Claude read the prompt from
stdin; Cursor receives a literal prompt argument:

```text
codex exec --json --dangerously-bypass-approvals-and-sandbox
  --skip-git-repo-check [--ephemeral] -c features.memories=false
  --cd <workspace> --model <model>
  -c 'model_reasoning_effort="<effort>"' [resume <thread id>] -- -

claude --print --verbose --output-format stream-json
  --include-partial-messages --permission-mode bypassPermissions
  (--no-session-persistence | --session-id <id> | --resume <id>)
  --model <model> --effort <effort>
  [--max-budget-usd <budget>] --input-format text

cursor-agent --force --print --output-format stream-json
  --stream-partial-output --trust --workspace <workspace>
  --model <model> [--resume <id>] -- <prompt>
```

In the default `iterations` mode a task is one process, and Codex and Claude do
not record the session (`--ephemeral`, `--no-session-persistence`). The `time`
and `tokens` modes keep the session so that it can be continued: Codex runs
without `--ephemeral` and a continuation adds `resume <thread id>`; Claude
starts with `--session-id` and continues with `--resume`; Cursor continues with
`--resume`. See
[Iteration and time budgets](../how-to/agents.md#iteration-and-time-budgets).

These are displayed across multiple lines for readability; launchers construct
argv lists, not shell command strings. Each resolved executable is invoked
directly, including paths with spaces. For stdin, the launcher passes a seekable
anonymous file containing the complete prompt. This avoids command-line size
limits and pipe-write stalls before timeout supervision starts. The same
transport is used by the QA auditor's model review.
Claude receives `IS_SANDBOX=1` and
`CLAUDE_CODE_DISABLE_AUTO_MEMORY=1` through its subprocess environment. Existing
permissive tool execution is retained for Arena's controlled runtime; it does
not turn a privileged container into a security sandbox. Cursor's `--trust`
applies to the prepared task workspace to avoid a headless trust prompt.
[Claude CLI reference](https://code.claude.com/docs/en/cli-reference).

All three retain the framework Python environment, report the CLI version and
resolved model settings, and capture streaming output. The launch command log
omits the prompt body and never dumps authentication files or environment values.
Persistent learned-memory disabling for Codex and Claude is preserved; these
options do not disable every user-configured plugin, MCP server, or instruction
source.

A nonzero CLI exit, terminal failure event, or timeout raises an error rather
than returning as successful agent execution. Timeouts and interrupted waits
terminate the invocation's process group, including tool/compiler children.
Candidate files are retained. The caller must record the agent failure and
decide whether/how to evaluate a retained candidate; a successful CLI process
alone never establishes kernel correctness or performance.

## Verification performed

The checks ran on an MI355X cluster node in the Docker runner's worker
environment: the default image, a private worker home copied from the host's
CLI state, and the launchers' own argv (`_build_command` in each
`agents/<agent_name>/launch_agent.py`). They did no GPU work.

Before the checks the CLIs were updated with their vendors' installers: Codex
from 0.162.0 to the 0.174.0 standalone release, and Claude Code from 2.1.303 to
2.1.337 (`claude install <version>`). `cursor-agent` was left at its version.

Each probe is one persisted session and a continuation of it, as a `time` or
`tokens` budget runs them, with a prompt that asks for a one-word reply and no
tool use. Only exit codes, event types, model names, usage counters and the
CLIs' error output were kept.

| Probe | Observation |
| --- | --- |
| Codex `gpt-6.2-astra`, `xhigh`, CLI 0.174.0 | Session exit 0 in 6.2 s, continuation exit 0 in 10.3 s; `turn.completed` reported 6 and then 12 output tokens for the thread |
| Codex `gpt-6.2-astra`, `low`, CLI 0.174.0 | Session and continuation exit 0 (9.5 s and 4.8 s) |
| Codex `gpt-6.2-astra`, CLI 0.162.0 | The service refused the model (`model_not_found`). The default needs a newer CLI than 0.162.0; 0.174.0 is the version tested |
| Codex under the [agent sandbox](../how-to/agents.md#agent-sandbox), CLI 0.174.0, before the launcher named the CLI's SQLite locations | Session exit 0; continuation exit 1, `thread/resume failed: list_turns is not supported yet`. CLI 0.162.0 had failed the same way in a task run with the earlier default model |
| Codex under the agent sandbox with the launcher's state directory, CLI 0.174.0, `low` and `xhigh` | Session and continuation exit 0 (6.3 s and 3.9 s; 6.9 s and 6.8 s); the thread is recorded in the state database |
| Claude `claude-opus-5-5`, `max`, CLI 2.1.337 (2026-12-08) | Session and continuation exit 0 (4.1 s and 2.4 s) with the same session ID; the init event, the assistant messages and `modelUsage` named `claude-opus-5-5` |
| Claude `claude-fable-5-2`, `max`, CLI 2.1.337 (the default until 2026-12-08) | Session and continuation exit 0 (4.9 s and 3.6 s) with the same session ID; the init event, the assistant messages and `modelUsage` named `claude-fable-5-2` |
| Claude under the agent sandbox, `claude-fable-5-2`, CLI 2.1.337 | Session and continuation exit 0 (4.4 s and 3.8 s) with the same session ID |
| Claude under the agent sandbox, `claude-opus-5-5`, CLI 2.1.337 (2026-12-08) | Not verified: the stored browser login stopped refreshing during the checks. Every case after the first, with and without the sandbox and with either model, ended with `OAuth session expired and could not be refreshed` |
| Cursor `composer-2.5` | Not verified: exit 1, `Authentication required`; `cursor-agent models` failed the same way on the host |

The Claude checks used a browser login, which each case copies into a private
worker home as a parallel run does. Such a login holds rotating credentials, and
a copy that refreshes them leaves the stored login stale; see
[Runtime and authentication behavior](../how-to/slurm-run.md#runtime-and-authentication-behavior)
for the long-lived token that unattended and parallel runs should use instead.

Under the agent sandbox a Codex session could not be continued until the
launcher named the CLI's SQLite locations. The CLI keeps a thread's record in
state databases, and it ran without them, saying so only with `RUST_LOG=warn`.
The operator's configuration placed `sqlite_home` in a directory the sandbox
does not grant. With a writable `sqlite_home` the databases still could not be
created (`while executing migration 23: ... unable to open database file`):
SQLite needed a temporary file and tried `/var/tmp`, where a system-call trace
showed the open refused with `EACCES`. A launch that may continue its session
now passes one private directory as `sqlite_home` and `SQLITE_TMPDIR`; see
[Iteration and time budgets](../how-to/agents.md#iteration-and-time-budgets).
The continuation also succeeded with `TMPDIR=/tmp` in place of
`SQLITE_TMPDIR`.

CPU regression command:

```bash
python3 -m pytest -q tests/test_cli_agents.py
```

The focused suite passed **93 tests**. It covers model/effort overrides,
literal argv and paths with spaces, malformed settings, optional spending
limits, explicit CLI errors, failure events with exit code zero, timeout
cleanup of an actual child process, session continuation in the `time` mode
and the private SQLite directory of a Codex launch. It uses fake CLIs and
requires no credentials or GPU. The test environment was CPython 3.12.15,
pytest 9.2.0, and PyYAML 6.0.4 in an isolated virtual environment. Live checks
are not run by pytest.

These probes establish that the selected models answer through the launchers'
commands and that a session can be continued. They are not task runs: prompt
construction, the evaluator and GPU kernels are covered by the integration
validation of the change that carries this record, and short requests say
nothing about model quality.
