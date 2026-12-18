# CLI agent defaults and verification

Verified on **2026-12-07**, using the installed Linux x86-64 CLIs and the
authenticated accounts available to the maintainer; the Claude Code default was
changed and checked again on **2026-12-08**, and on **2026-12-09** the Cursor
default was changed and checked and Grok Build was added. This is a dated
verification record, not a promise that every account or provider has the same model access.
The executable defaults remain in each agent's `agent_config.yaml`; when this
page and a configuration file disagree, the file is what runs.

## Defaults and model evidence

| Integration | Selected model | Effort | CLI tested | Evidence |
| --- | --- | --- | --- | --- |
| [Codex](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/codex/agent_config.yaml) | `gpt-6.2-astra` | `xhigh` | `codex-cli 0.174.0` | The CLI's model catalog (`codex debug models`); a session and a resumed session through the launcher's argv in the Docker worker environment |
| [Claude Code](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/claude_code/agent_config.yaml) | `claude-opus-5-5` | `max` | `2.1.337` | Official model configuration documentation; a session and a resumed session through the launcher's argv, both reporting this exact model |
| [Cursor](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/cursor/agent_config.yaml) | `grok-4.7-xhigh` | In the model ID (`xhigh`) | `2026.09.10-fd3934a` | The account's `cursor-agent models` listing; a session that ran a shell command and a resumed session through the launcher's argv in the Docker worker environment, also under the agent sandbox; one task run (2026-12-09) |
| [Grok Build](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/grok_build/agent_config.yaml) | `grok-4.7` | Model default | `grok 2.0.15` | `grok models` names it as the account's default. **No model session has run**: the provider refused every session for the account (see [Grok Build](#grok-build)) |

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

Cursor moves from `composer-2.5` to `grok-4.7-xhigh` (2026-12-09). The newer
Grok Build CLI of the same product defaults to Grok 4.7, and the Cursor CLI
lists it in four effort variants (`low`, `medium`, `high`, `xhigh`); this
integration takes the highest, as the Codex and Claude Code defaults do. The
CLI reports the model as `Grok 4.7 256K Extra High`. `composer-2.5`, still the
only Composer generation in the listing, stays selectable with a run-level
override. On 2026-12-08 every Cursor command had ended with `Authentication
required` although the status command reported a login; the checks below ran
after a new login. The documentation's
model marketing names are not necessarily CLI IDs. Use the installed CLI's
account-specific
`cursor-agent models` listing to select IDs; do not assume that an ID another
provider's CLI accepts is accepted by Cursor.
[Models](https://docs.grok.com/build/agents-window/models-and-pricing).

The product was renamed Grok Build on 2026-11-30. Its documentation describes a
newer command-line client, `grok`, whose options differ from the ones the
Cursor launcher passes, and the `cursor.com/docs/cli` pages cited by the
earlier revision of this record now lead there. The `cursor` integration keeps
targeting the `cursor-agent` command at the version in the table, with the
installed CLI's `--help` as the reference for its options. The newer client is
a separate integration, `grok_build`; see [Grok Build](#grok-build).

### Grok Build

`agent.template: grok_build` runs the `grok` command. The launcher
is written from the user guide the CLI installs with itself (version 2.0.15,
`docs/user-guide/14-headless-mode.md` in its home directory) and from its
`--help`:

```text
grok --output-format stream-json --always-approve --no-auto-update --no-memory
  --verbatim --cwd <workspace> --model <model> [--reasoning-effort <effort>]
  --single < <prompt>
```

`--single` is the headless mode; with no prompt after it the CLI reads the
prompt from stdin, where the launcher passes it as it does for Codex and
Claude. `stream-json` is the event stream of the Cursor Agent CLI, which the
launcher reads with the Cursor launcher's reader: an init event with the
session ID and the model, assistant and tool events, and a final `result` event
with the token counts. A run that fails writes no `result` event; its error is
on stderr and its exit code is not zero. `--always-approve` lets tool calls run
without the approval a headless run cannot give, `--no-memory` and
`--no-auto-update` keep earlier sessions and a newer release out of the run,
and `--verbatim` sends the prompt as written instead of reading a leading `/`
as a command. `effort` is optional and passed as `--reasoning-effort`; the
levels a model accepts are the CLI's to check.

The account the checks used signs in through the Cursor login. For it the
provider refuses every session with `Permission Denied: Grok Build isn't
available for this account yet`, for the default model and for eight others
from the CLI's list. What that leaves verified and unverified:

| | |
| --- | --- |
| Verified in the worker environment of the Docker runner, with and without Landlock enforced | The runner's check (`grok --version`, `grok whoami`) passes in a worker home that holds only `auth.json` and `config.toml` from the host's `~/.grok`. The launcher's command creates a session: the init event names `grok-4.7`, with `--model grok-4.7` and with no `--model`; `--reasoning-effort high` is accepted. The stream's own `user` event repeats the prompt byte for byte, for a prompt that starts with `--` or `/` and for one of 200 kB. The refusal reaches the launcher as exit code 1 with the message on stderr, and the launcher raises. No `grok` process is left afterwards |
| Why the prompt is on stdin | As an argument, a prompt that starts with `--` ends in a usage error (exit 2) unless it is attached as `--single=<prompt>`, and one of 200 kB cannot be started at all (`Argument list too long`) |
| Not verified | Any model reply, tool call or `result` event; the token counts of a real run, and whether its output count includes reasoning; that tool calls run without approval (the init event reported `permissionMode: default` with `--always-approve`, `--yolo` and `--permission-mode bypassPermissions` alike, where the guide says `bypassPermissions`); continuing a session; what a stop at the time limit leaves of the CLI's background service and the tools it started |

Until a session has run, the integration is limited accordingly: one session
per task (`budget_mode: iterations`; `limits` is refused), no
[agent sandbox](../how-to/agents.md#agent-sandbox) (`auto` runs it unconfined
and records why, `landlock` refuses the run), and no
[GPU sharing](../how-to/parallel-run.md#share-a-gpu-between-agents).
`make docker-check-agents` shows that the CLI is signed in, not that the
account may start a session.

DeepSeek Harness pins its CLI version and documents its model and provider
settings in the
[DeepSeek guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/deepseek_harness/README.md).
It was not re-verified for this record: the pinned version was not installed
where the checks ran. Newer releases of that CLI change its configuration format,
so moving the pin needs its own qualification.

Qwen Code pins its CLI version, and names its default model and reasoning
effort, in its
[agent_config.yaml](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/qwen_code/agent_config.yaml); the
[Qwen Code guide](https://github.com/AMD-AGI/AgentKernelArena/blob/main/agents/qwen_code/README.md)
documents the endpoint settings and lists what the launcher relies on in the
CLI, with the upstream source each point was read from. Nothing about it was
verified for this record: the integration has run only against a fake CLI in
its offline tests, not with the pinned CLI, a served model or a GPU.

## Run-level overrides

The Codex, Claude Code and Cursor launchers read known settings from the run
config's `agent` mapping, with precedence over their agent-local defaults:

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
CLI. This limit is not a run-wide cap across multiple tasks; in the `limits`
budget mode it applies to each continued process separately.
`max_iterations` is prompt guidance, not a CLI-enforced turn limit.
`budget_mode` (`iterations` by default, or `limits`) applies to all
three; see [Agent budgets](../how-to/agents.md#agent-budgets).
An explicit `model: null` omits the model argument and delegates selection to
the CLI; omitting the field uses Arena's checked-in default. Explicit
`effort: null` similarly omits that flag.

DeepSeek Harness and Qwen Code also support `budget_mode`, each with its own
model/provider settings described in its guide. Grok Build reads `model`, `effort`,
`timeout_seconds`, `max_iterations` and `python_path`, and accepts only the
default `budget_mode`.

In `iterations` mode all three CLI prompts also expose the resolved
per-invocation time budget and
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
codex exec --json -c 'sandbox_mode="danger-full-access"'
  -c 'approval_policy="on-request"'
  --skip-git-repo-check [--ephemeral] -c features.memories=false
  -c 'web_search="disabled"' --cd <workspace>
  [-c 'sqlite_home="<state directory>"'] --model <model>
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

The Grok Build command is under [Grok Build](#grok-build).

In the default `iterations` mode a task is one process, and Codex and Claude do
not record the session (`--ephemeral`, `--no-session-persistence`). The `limits`
mode keeps the session so that one that ends in an error can be continued:
Codex runs without `--ephemeral` and a continuation adds `resume <thread id>`;
Claude starts with `--session-id` and continues with `--resume`; Cursor
continues with `--resume`. See
[Agent budgets](../how-to/agents.md#agent-budgets).

These are displayed across multiple lines for readability; launchers construct
argv lists, not shell command strings. Each resolved executable is invoked
directly, including paths with spaces. For stdin, the launcher passes a seekable
anonymous file containing the complete prompt. This avoids command-line size
limits and pipe-write stalls before timeout supervision starts. The same
transport is used by the QA auditor's model review.
Codex gets full access through two configuration overrides
(`sandbox_mode="danger-full-access"`, `approval_policy="on-request"`) and not
through `--dangerously-bypass-approvals-and-sandbox`. The flag gives the same
access but also sets the approval policy to `never`; where an account's managed
requirements forbid that policy, the CLI rejects every command of the agent.
With full access an ordinary shell command needs no approval. Nobody answers an
approval request in a headless run, so a call that still raised one would not be
approved.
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
| Claude under the agent sandbox, `claude-opus-5-5`, CLI 2.1.337 (2026-12-08) | Not verified that day: the stored browser login stopped refreshing during the checks. Every case after the first, with and without the sandbox and with either model, ended with `OAuth session expired and could not be refreshed` |
| Claude under the agent sandbox, `claude-opus-5-5`, CLI 2.1.337 (2026-12-09, after a new login) | Session and continuation exit 0 (3.8 s and 3.1 s) with the same session ID; the init event, the assistant messages and `modelUsage` named `claude-opus-5-5` |
| Cursor `composer-2.5` (2026-12-08) | Not verified that day: exit 1, `Authentication required`; `cursor-agent models` failed the same way on the host |
| Cursor `grok-4.7-xhigh`, CLI `2026.09.10-fd3934a` (2026-12-09), through the launcher's argv in the worker environment | A session that had to run one shell command, then a continuation: exit 0 (7.5 s and 5.4 s). The command ran without an approval prompt, the continuation recalled the first reply, and the CLI named the model `Grok 4.7 256K Extra High`. `usage` named input, output, cache-read and cache-write tokens |
| The same under the agent sandbox (Landlock enforced) | Exit 0 (4.9 s and 4.2 s); the command ran |
| Cursor `grok-4.7-high` and `composer-2.5`, same check without the sandbox | Exit 0 for both (5.3 s and 4.0 s; 4.9 s and 4.0 s); the CLI named them `Grok 4.7 256K High` and `Composer 2.5` |
| Cursor `grok-4.7-xhigh`, one task run through the Docker runner (2026-12-09): `triton/normalization/rms_norm/bf16_h8192` on one MI355X, agent sandbox on, evaluation tools off, one iteration with a 1200 s limit, the model named in the run configuration | The agent ended its session itself after 1092 s with a changed candidate, which compiled, passed the correctness cases and was accepted at 1.49x. Sandbox status `enforced`; no container was left. One run of one task shows that the integration works with this model, not how the model ranks |
| Cursor `composer-2.5`, CLI `2026.09.10-fd3934a` (2026-12-09, after a new login; on the host, outside the worker) | `cursor-agent models` listed it as the current model; a session with the launcher's options except `--stream-partial-output` exited 0 with a `result` event whose `usage` named input, output, cache-read and cache-write tokens |

The Claude checks used a browser login, which each case copies into a private
worker home as a parallel run does. The failure on 2026-12-08 came about 28
days after that login's sign-in. For the sign-in that replaced it the CLI
reports an end 26 to 29 days after sign-in
(`Sign-in ends: between 2027-01-04 and 2027-01-07`, CLI 2.1.337), so the
login most likely reached its end. Two things stay open. The failure began one
minute after a session from another copy had succeeded, and the provider does
not document what a renewal in one copy does to the login the host still
holds; that was not tested. And the CLI gave its general message, not the one
it has for a sign-in at its time limit. With a fixture token in
`CLAUDE_CODE_OAUTH_TOKEN` and no login files (2026-12-09), the runner's check
printed `claude_login=CLAUDE_CODE_OAUTH_TOKEN (long-lived token; a run renews
nothing)` in the worker environment, and a task launch ended in 3.4 s with
`Claude Code could not sign in with the token in CLAUDE_CODE_OAUTH_TOKEN:
Failed to authenticate. API Error: 401 Invalid bearer token`. A session with a
real long-lived token was not run. See
[Agent logins in a run](../how-to/agents.md#agent-logins-in-a-run).

Under the agent sandbox a Codex session could not be continued until the
launcher named the CLI's SQLite locations. The CLI keeps a thread's record in
state databases, and it ran without them, saying so only with `RUST_LOG=warn`.
The operator's configuration placed `sqlite_home` in a directory the sandbox
does not grant. With a writable `sqlite_home` the databases still could not be
created (`while executing migration 23: ... unable to open database file`):
SQLite needed a temporary file and tried `/var/tmp`, where a system-call trace
showed the open refused with `EACCES`. A launch that may continue its session
now passes one private directory as `sqlite_home` and `SQLITE_TMPDIR`; see
[Agent budgets](../how-to/agents.md#agent-budgets).
The continuation also succeeded with `TMPDIR=/tmp` in place of
`SQLITE_TMPDIR`.

CPU regression command:

```bash
python3 -m pytest -q tests/test_cli_agents.py
```

The focused suite passed **123 tests**. It covers model/effort overrides,
literal argv and paths with spaces, malformed settings, optional spending
limits, explicit CLI errors, failure events with exit code zero, timeout
cleanup of an actual child process, session continuation in the `time` mode,
the private SQLite directory of a Codex launch, and for Grok Build the
command, the prompt on stdin and a session the provider refuses. It uses fake CLIs and
requires no credentials or GPU. The test environment was CPython 3.12.15,
pytest 9.2.0, and PyYAML 6.0.4 in an isolated virtual environment. Live checks
are not run by pytest.

These probes establish that the selected models answer through the launchers'
commands and that a session can be continued. They are not task runs: prompt
construction, the evaluator and GPU kernels are covered by the integration
validation of the change that carries this record, and short requests say
nothing about model quality.
