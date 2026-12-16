# Qwen Code agent

This integration runs the upstream [`qwen` CLI](https://github.com/QwenLM/qwen-code)
headless against an OpenAI-compatible endpoint that serves a Qwen model, for
example a vLLM or SGLang server of your own. It uses Arena's standard task
prompt, works in the copied task workspace, and leaves compilation,
correctness, performance measurement, harness protection, and scoring to Arena.

Arena starts
`qwen --auth-type openai --model <model> --approval-mode yolo --output-format stream-json`
with the complete prompt on stdin, and gives the CLI a home directory of its own
that holds a settings file written for the launch. See the upstream
[headless guide](https://github.com/QwenLM/qwen-code/blob/v0.30.1/docs/users/features/headless.md)
and [model provider reference](https://github.com/QwenLM/qwen-code/blob/v0.30.1/docs/users/configuration/model-providers.md).

## Install and configure

Use a dedicated Linux Node.js installation on the GPU host (version 22 or
newer, which the CLI requires), with `node` and npm's global `qwen` executable
in the same prefix. The Docker runner mounts that prefix read-only. It can be
selected explicitly through `AKA_NODE_PREFIX`. Install the version from
[agent_config.yaml](agent_config.yaml), not `latest`: the launcher writes that
release's settings file and reads its output format, and refuses any other
version.

From the Arena repository root:

```bash
QWEN_VERSION=$(sed -n 's/^cli_version: //p' agents/qwen_code/agent_config.yaml)
npm install --global --ignore-scripts "@qwen-code/qwen-code@$QWEN_VERSION"
qwen --version

# The OpenAI-compatible endpoint of the model, with its /v1 path.
export QWEN_BASE_URL=http://<host>:<port>/v1

# Only for an endpoint that asks for a key. Enter it without putting its
# literal value in shell history.
read -rsp 'Endpoint API key: ' QWEN_API_KEY
echo
export QWEN_API_KEY
```

There is no default endpoint: `agent.base_url` in the run config or
`QWEN_BASE_URL` must name it, and a launch without either fails before the CLI
starts. `QWEN_API_KEY` is optional. A self-served endpoint needs no key, and the
CLI refuses to start without one, so the launcher then gives it a placeholder
and says so in the log.

`QWEN_BASE_URL` and `QWEN_API_KEY` are Arena's names, not the CLI's. The
launcher reads them, removes every inherited `QWEN_*`, `OPENAI_*`,
`DASHSCOPE_*` and `GEMINI_*` variable from the CLI's environment, points the
settings file at the endpoint through Arena's local model gateway, and passes
the key in the one variable that the settings file names. Arena does not import a host `~/.qwen` directory, an OAuth
login, or a Coding Plan configuration. Record the Node version and installed
dependency tree (`npm ls --global --all --json`) with your experiment
environment; the top-level CLI pin alone does not freeze npm's transitive
dependency resolution.

Agent defaults live in [agent_config.yaml](agent_config.yaml), which is also the
source of truth for the default model. The run config's `agent` mapping can
override the settings below except `cli_version`, which remains pinned by the
integration:

| Setting | Meaning |
| --- | --- |
| `cli_version` | Required installed CLI version; update only after checking compatibility |
| `model` | The id the endpoint serves the model under |
| `reasoning_effort` | `off`, `low`, `high`, or `xhigh`; see [Reasoning effort](#reasoning-effort) |
| `base_url` | The endpoint, with its `/v1` path; null uses `QWEN_BASE_URL` |
| `api_key_header` | Header name the endpoint takes the API key in, when it is not the CLI's `Authorization: Bearer`; null (default) sends the key as the CLI does. See [Endpoints with their own key header](#endpoints-with-their-own-key-header) |
| `context_window` | The context window the endpoint serves, in tokens; null lets the CLI decide from the model id |
| `max_tokens` | A fixed limit on one response's output tokens, not a total session budget; null keeps the CLI's own limit, which it raises once for a response that was cut off |
| `max_iterations` | Prompt guidance in `iterations` mode, not a hard turn limit; unused in `limits` mode |
| `budget_mode` | `iterations` (default) asks for up to `max_iterations` versions; `limits` lets the agent work until it stops or reaches the run's time or token limit, and continues the same conversation after a session that ended in an error or, at most twice in a run, ended normally without the agent's stop report |
| `timeout_seconds` | Positive time limit; in `limits` mode it is agent time and covers all sessions together; included in the prompt and enforced by stopping the process group on expiry |
| `python_path` | Optional in-container Python interpreter; null uses Arena's interpreter |

For example, a short run against a server on the same network:

```yaml
agent:
  template: qwen_code
  base_url: http://<host>:<port>/v1
  context_window: 262144
  timeout_seconds: 1200
  max_iterations: 1
```

Set `context_window` to what the server actually serves (vLLM reports it as
`max_model_len` in `/v1/models`) when that is less than the model's full window
or the served id does not start with `qwen`; the CLI sizes its requests from
it. The server needs tool calling and a reasoning parser enabled, because the
CLI sends tool definitions with every request.

### Reasoning effort

`reasoning_effort` is the level the model's chat template takes. The launcher
sends it as `chat_template_kwargs.reasoning_effort` in every request, which a
vLLM or SGLang server passes to the template. `off` is also sent as
`enable_thinking: false`, the switch the CLI itself uses for these servers.

Requests the CLI makes beside the conversation (for example to compress a long
history) switch thinking off with `enable_thinking: false` and still carry the
configured level. A server whose template takes both refuses the pair (SGLang
answers a Qwen4 request with HTTP 400, `conflict thinking settings`); the
compression then fails and the session ends once its history no longer fits.
The launcher therefore sends every such request with the level `off`. It does
this in Arena's local
[model gateway](../../docs/how-to/agents.md#how-model-usage-is-counted), which
every Qwen Code launch goes through: the task's gateway in `limits` mode, one
of the launch's own otherwise, which forwards without counting. That includes a
`limits` run with `token_budget.gateway: false`: the setting switches the
task's metering gateway off, not the forwarding. The gateway reaches an
`http://` endpoint
directly and an `https://` endpoint through the configured HTTPS proxy.

This targets a server that applies the chat template. An endpoint that takes
the level in another request field needs a change in `_reasoning()` of
[launch_agent.py](launch_agent.py), the one place that knows the wire format.
Use `reasoning_effort` for Qwen Code; the other CLI integrations' `effort` field
is not a Qwen Code setting.

### Budget modes

The shared budget guidance asks the agent to retain its best candidate at the
declared paths and leave time for required checks. It does not weaken task
acceptance or guarantee timely completion. To let the agent decide how long to
work, within the limits every agent gets, select:

```yaml
agent:
  template: qwen_code
  budget_mode: limits
```

The prompt states the limits and has no iteration-count target. A session that
ends normally with the agent's stop report written ends the run. Two other
ends are continued in the same conversation: a session that ends in an error,
and, at most twice in a run, a session that ends normally without the stop
report, which the agent is then asked to write if it is done. For a
continuation the
launcher keeps the same isolated home and task directory, reads the session id
from the first process's output, and passes it as `--resume <session id>`, with
a prompt that states what is left and a process timeout bounded by the remaining
agent time. A first process that names no session id cannot be continued; a
continuation that reports another session id fails rather than counting as the
same conversation. See the shared
[budget rules](../../docs/how-to/agents.md#agent-budgets).

A session counts as ended in an error when the process exits with a non-zero
code, and also when it exits with code 0 but did not finish a turn: no result
message, an error result, an empty final text, or a final text that is a model
API error (`[API Error: ...`). In `iterations` mode each of these fails the
agent launch.

Token usage is read from the CLI's output. Every model response, of the main
conversation or of a sub-agent, feeds the task's token meter as it arrives where
the [model gateway](../../docs/how-to/agents.md#how-model-usage-is-counted) is
not counting; the result message's total is what the run's cost record keeps.
The CLI reports the provider's chat-completions numbers: input tokens include
cached tokens and output tokens include reasoning. A process that is stopped
before its result message is reported from the responses its output showed and
marked as a lower bound. The endpoint is self-served, so no dollar cost is
reported.

### Endpoints with their own key header

Some endpoints, such as a company's model gateway, serve the model on a
compatible route but take the API key under a header name of their own. The CLI
always sends `Authorization: Bearer`. Name the header, and the launcher sends
the CLI through Arena's local
[model gateway](../../docs/how-to/agents.md#how-model-usage-is-counted), which
forwards each request with the same key under that name:

```yaml
agent:
  template: qwen_code
  model: <the endpoint's model id>
  base_url: https://<endpoint>/<route>
  api_key_header: <Header-Name>
```

`QWEN_API_KEY` holds the endpoint's key as usual; it is not written to the
YAML, the settings file or the gateway's log. Do not put credentials in the URL
or YAML. The launcher refuses an endpoint URL that names a user or a password
(`user:password@host`), in `base_url` and in `QWEN_BASE_URL`, and the gateway
refuses one with a query. The launch's `invocation.json` names the endpoint by
its scheme, host, port and path.

## Run through Docker

```bash
CONFIG_PATH=example_configs/quickstart_qwen_code_mi355x.yaml

make docker-smoke
make docker-check-agents CONFIG="$CONFIG_PATH"
make docker-run CONFIG="$CONFIG_PATH"

# Multiple GPUs, with an independent session per task:
make docker-parallel-run CONFIG="$CONFIG_PATH" GPU_IDS=0,1
```

The example targets MI355X; on another GPU, copy it and set `target_gpu_model`
and the task list to match the hardware. The runner forwards `QWEN_BASE_URL` and
`QWEN_API_KEY` to the container by name when they are set, so the endpoint must
be reachable from inside the worker containers, which share the host's network.

`docker-check-agents` checks executable availability and the exact CLI version,
and reports whether an endpoint and a key are set, without making a model
request. It does not prove that the endpoint is reachable or serves the selected
model. An explicit `AGENTS=qwen_code` also works. `AGENTS=all` retains its
existing meaning (Cursor, Claude Code, and Codex); Qwen Code remains opt-in.

On a GPU-less Slurm/Spur login node, install the Node prefix on shared storage,
export the same environment variables, and use:

```bash
CONFIG_PATH=example_configs/quickstart_qwen_code_mi355x.yaml
make slurm-smoke
make slurm-check-agents CONFIG="$CONFIG_PATH"
make slurm-run CONFIG="$CONFIG_PATH" RUN_ARGS="--run-suffix qwen_smoke"
```

See [the Slurm guide](../../docs/how-to/slurm-run.md) for resource selection and
batch submission.

This integration has so far been exercised only by the offline checks below,
which use a fake CLI. It has not been run with the real CLI against a served
model, and no GPU task run has been recorded for it; treat the first such run as
its qualification, not as a result to compare.

Every task launch creates a fresh `.qwen_code-*` directory inside its task
workspace. It preserves the prompt, the invocation settings, stdout/stderr logs,
and a separate `home/` that holds the credential-free `settings.json` and the
CLI's session records. In `limits` mode, `session-0001/`, `session-0002/`, and
so on preserve each session's prompt, logs, resume ID, and effective timeout
without overwriting earlier evidence. Retries create another task state
directory and home rather than reusing past runs.
Nonzero CLI exits and unfinished turns raise an agent failure; in `limits` mode
only after the session could not be continued. A timeout raises `TimeoutError`
in `iterations` mode; in `limits` mode a session stopped at the time limit is
the normal end of the run. Arena records `agent_execution` separately and
independently evaluates any retained candidate; a passing candidate does not
turn a failed invocation into a completed agent run. The shared task prompt and
`ARENA_TASK_CONTEXT`, `ARENA_VALIDATION_CONTEXT`, and `ARENA_EVAL_PHASE`
environment variables reach the CLI unchanged. The prompt comes from the
workspace's resolved `config.yaml` (built by `src/prompt_builder.py`); task
commands (`python3 -m _aka_eval.evaluate ...`), the frozen baseline, final
reports, and exports remain owned by the shared framework.
Output captured by the adapter redacts the configured API key; the CLI's session
records are third-party artifacts and should be reviewed before sharing.

## What the launcher relies on in the CLI

Read from the upstream source and documentation at tag `v0.30.1`; paths are
relative to that repository.

| Behavior | Where it is defined |
| --- | --- |
| `qwen --version` prints the bare version of the installation it would run: `CLI_VERSION` when set, else an update installed under the CLI's home, else the package. The launcher removes `CLI_VERSION` and checks with an empty home | `scripts/cli-entry.js` |
| `--auth-type`, `--model`, `--approval-mode`, `--output-format`, `--resume`; the prompt is read from a stdin that is not a terminal | `packages/cli/src/config/top-level-options.ts`, `packages/cli/src/utils/readStdin.ts`, `docs/users/features/headless.md` |
| `QWEN_HOME` holds settings, credentials and memory; `QWEN_RUNTIME_DIR` holds session records and temporary files | `packages/core/src/config/storage.ts` |
| The settings the launcher writes, and the version of the settings format | `packages/cli/src/config/settingsSchema.ts`, `packages/cli/src/config/settings.ts` |
| A `modelProviders` entry is complete in itself (endpoint, key variable, context window, reasoning, `extra_body`), and the key is read from the environment variable it names | `docs/users/configuration/model-providers.md` |
| The `qwen-chat-template` reasoning profile sends `chat_template_kwargs.enable_thinking`; `extra_body` is copied into the request | `packages/core/src/core/openaiContentGenerator/pipeline.ts`, `packages/core/src/core/openaiContentGenerator/provider/default.ts` |
| A request beside the conversation carries `chat_template_kwargs: {reasoning_effort: <level>, enable_thinking: false}`, and a refused history compression ends the session with `compression status: COMPRESSION_FAILED_API_ERROR` | Observed with the pinned release against an SGLang server (requests logged in front of the server) |
| `QWEN_USAGE_STATISTICS_ENABLED`, `QWEN_TELEMETRY_ENABLED`, `QWEN_CODE_MODELS_DEV_REFRESH`, `QWEN_CODE_UNATTENDED_RETRY`, `QWEN_CODE_SUPPRESS_YOLO_WARNING`, `QWEN_CODE_MAX_OUTPUT_TOKENS` | `packages/core/src/telemetry/config.ts`, `packages/core/src/models/model-catalog-refresh.ts`, `packages/core/src/utils/retry.ts`, `docs/users/features/headless.md`, `packages/core/src/core/tokenLimits.ts` |
| Stream messages: `system`, `assistant` (with the response's usage) and `result` (with `subtype`, `is_error`, the final text and the usage total); every message carries `session_id` | `packages/cli/src/nonInteractive/types.ts` |
| Usage fields: `input_tokens` is the provider's `prompt_tokens`, `output_tokens` its `completion_tokens`, `cache_read_input_tokens` its cached prompt tokens | `packages/core/src/core/openaiContentGenerator/converter.ts` |
| A result's usage is computed from the session's metrics, and a resumed session replays the usage it had recorded, so it is the session's running total | `packages/cli/src/nonInteractive/nonInteractiveHelpers.ts`, `packages/core/src/core/client.ts` |
| A failed model request ends the session with an error result and a non-zero exit code; its text form is `[API Error: ...]` | `packages/cli/src/nonInteractiveCli.ts`, `packages/cli/src/utils/errors.ts`, `packages/core/src/utils/errorParsing.ts` |

The last row is what the pinned release does. The launcher does not depend on
it: an exit with code 0 also counts as a failure when the turn did not finish.

## Security and reproducibility review

- Runtime execution uses an installed, version-checked `qwen` binary with an
  argument list and file-backed stdin. The launcher does not invoke a shell,
  `npx`, install packages, clone repositories, or download extensions during a
  run. Installation is an explicit dependency setup step; npm packages are
  third-party code and the documented installation disables install hooks.
  Use a dedicated Node prefix containing only the runtime and required packages.
- Docker mounts that installation read-only and forwards only `QWEN_API_KEY`
  and `QWEN_BASE_URL` for explicitly selected Qwen Code runs. Secrets are
  forwarded by environment variable name, not embedded in Docker arguments,
  prompts, the settings file, or invocation metadata. The CLI process holds the
  key in its environment, and so do the commands it runs.
- Each task launch/retry gets a new `QWEN_HOME`; only its own continuations
  reuse that home and exact session ID. The settings file switches off
  automatic updates, usage statistics, telemetry, the models.dev catalog
  download, IDE integration, managed memory, automatic skill review, and the
  CLI's own sandbox, and removes the default two-minute timeout of a shell
  command. Model requests still send the task context and tool results to the
  configured endpoint.
- Not controlled by the launcher: a system settings file of the CLI
  (`/etc/qwen-code/settings.json`) takes precedence over the settings written
  here, so the runtime image must not ship one; the CLI also reads `.env` files
  from the working directory upward and from the home directory of the process,
  without replacing variables that are already set; and it loads `QWEN.md` and
  `AGENTS.md` context files from the workspace upward. The
  [agent sandbox](../../docs/how-to/agents.md#agent-sandbox) keeps the
  repository checkout out of reach.
- HTTP 429 and 529 responses are retried for as long as it takes
  (`QWEN_CODE_UNATTENDED_RETRY`); other failed requests use the CLI's default
  retries and timeouts. `timeout_seconds` bounds the run in every case.
- `--approval-mode yolo` makes GPU compilation and tools noninteractive inside
  the existing Arena container. Like the other Arena integrations, this is
  privileged agent execution, not a security sandbox. Process-group cleanup
  stops ordinary tool descendants before returning to the evaluator, including
  after a normal parent exit. Tools that deliberately create a separate session
  remain outside that process-group boundary.

Offline regression checks:

```bash
python3 -m pytest -q tests/test_qwen_code.py
make check-docker-runner
```

These checks exercise a local fake CLI and Docker argument construction, not
the real CLI, model quality, API access, GPU correctness, or performance.
Validate those with a Docker task run on compatible hardware before using
results in a comparison.
