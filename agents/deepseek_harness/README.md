# DeepSeek Harness agent

This integration runs the upstream [`dsh` CLI](https://github.com/deepseek-ai/deepseek-harness)
in its one-shot `headless` profile. It uses Arena's standard task prompt,
works in the copied task workspace, and leaves compilation, correctness,
performance measurement, harness protection, and scoring to Arena.

For interactive use outside Arena, upstream provides `dsh web`. Arena uses
`dsh --profile headless --patch <invocation-patch> --json`, with the complete
prompt on stdin. See the upstream [headless guide](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/bundle/headless/README.md).

## Install and configure

Use a dedicated Linux Node.js 24 installation on the GPU host, with `node`
and npm's global `dsh` executable in the same prefix. The Docker runner mounts
that prefix read-only. It can be selected explicitly through `AKA_NODE_PREFIX`.
Install the version from [agent_config.yaml](agent_config.yaml), not `latest`:
the CLI is in developer preview, and earlier releases lack stdin/JSON support.

From the Arena repository root:

```bash
DSH_VERSION=$(sed -n 's/^cli_version: //p' agents/deepseek_harness/agent_config.yaml)
npm install --global --ignore-scripts "@deepseek-ai/dsh@$DSH_VERSION"
dsh --version

# Enter the key without putting its literal value in shell history.
read -rsp 'DeepSeek API key: ' DEEPSEEK_API_KEY
echo
export DEEPSEEK_API_KEY
```

Authentication is through `DEEPSEEK_API_KEY`; Arena does not import Web UI
login state or host `~/.dsh` profiles. The launcher requires the configured CLI
version exactly. Record the Node version and installed dependency tree
(`npm ls --global --all --json`) with your experiment environment; the top-level
CLI pin alone does not freeze npm's transitive dependency resolution.

Agent defaults live in [agent_config.yaml](agent_config.yaml). The run config's
`agent` mapping can override the settings below except `cli_version`, which
remains pinned by the integration:

| Setting | Meaning |
| --- | --- |
| `cli_version` | Required installed CLI version; update only after checking compatibility |
| `model` | Model ID for the upstream `deepseek-official` provider |
| `reasoning_effort` | `off`, `low`, `high`, or `max`; defaults to `max` |
| `protocol` | `chat-completions` or `messages`; must match the endpoint |
| `base_url` | Endpoint override; null uses `DEEPSEEK_BASE_URL`, then upstream's protocol default |
| `api_key_header` | Header name the endpoint takes the API key in, when it is not the CLI's `Authorization: Bearer`; null (default) sends the key as the CLI does. See [Endpoints with their own key header](#endpoints-with-their-own-key-header) |
| `max_tokens` | Output limit of one response, reasoning included; not a run budget. A response that reaches it ends the session in an error, so it must stay above the model's longest reasoning at the chosen `reasoning_effort` and within the endpoint's own output limit |
| `max_iterations` | Defaults to 9 versions; prompt guidance in `iterations` mode, not a hard turn limit; unused in `limits` mode |
| `budget_mode` | `iterations` (default) asks for up to `max_iterations` versions; `limits` lets the agent work until it stops or reaches the run's time or token limit, and continues the same conversation only after a session that ended in an error |
| `timeout_seconds` | Positive time limit; in `limits` mode it is agent time and covers all sessions together; included in the prompt and enforced by stopping the process group on expiry |
| `python_path` | Optional in-container Python interpreter; null uses Arena's interpreter |

For example, budget a short run without editing shared defaults:

```yaml
agent:
  template: deepseek_harness
  timeout_seconds: 1200
  max_iterations: 1
```

The shared budget guidance asks the agent to retain its best candidate at the
declared paths and leave time for required checks. It does not weaken task
acceptance or guarantee timely completion. Use `reasoning_effort` for DeepSeek;
the other CLI integrations' `effort` field is not a DeepSeek setting.

To let the agent decide how long to work, within the limits every agent gets,
select:

```yaml
agent:
  template: deepseek_harness
  budget_mode: limits
```

The prompt states the limits and has no iteration-count target; the session's
normal end ends the run. A session that ends in an error is continued: the
runner retains the same isolated home and task directory, reads the first
run's `session` event, and passes its exact `sessionId` as `--session-id`,
with a prompt that states what is left and a process timeout bounded by the
remaining agent time. A missing ID stops further continuations; a missing or
mismatched persisted session fails rather than starting a fresh conversation.
See the shared [budget rules](../../docs/how-to/agents.md#agent-budgets).

### Endpoints with their own key header

Some endpoints, such as a company's model gateway, serve the DeepSeek models on
a compatible route but take the API key under a header name of their own. The
CLI always sends `Authorization: Bearer`. Name the header, and the launcher
sends the CLI through Arena's local
[model gateway](../../docs/how-to/agents.md#how-model-usage-is-counted), which
forwards each request with the same key under that name:

```yaml
agent:
  template: deepseek_harness
  model: <the endpoint's model id>
  protocol: chat-completions
  base_url: https://<endpoint>/<route>
  api_key_header: <Header-Name>
```

`DEEPSEEK_API_KEY` holds the endpoint's key as usual; it is not written to the
YAML, the patch file or the gateway's log. The setting needs `base_url` or
`DEEPSEEK_BASE_URL` (or the default endpoint of `chat-completions`).

This adapter configures the DeepSeek provider. Other upstream providers and
custom plugins are not exposed by this integration. For gateways, use a URL
compatible with the chosen protocol; do not put credentials in the URL or YAML.

## Run through Docker

Select the configuration matching the physical GPU:

```bash
CONFIG_PATH=example_configs/quickstart_deepseek_harness_mi300.yaml
# On MI355X instead:
# CONFIG_PATH=example_configs/quickstart_deepseek_harness_mi355x.yaml

make docker-smoke
make docker-check-agents CONFIG="$CONFIG_PATH"
make docker-run CONFIG="$CONFIG_PATH"

# Multiple GPUs, with an independent session per task:
make docker-parallel-run CONFIG="$CONFIG_PATH" GPU_IDS=0,1
```

`docker-check-agents` checks executable availability, the exact CLI version,
and API-key presence without making a paid API request. It does not prove that
the key, endpoint, or selected model will accept requests. An explicit
`AGENTS=deepseek_harness` also works. `AGENTS=all` retains its existing meaning
(Cursor, Claude Code, and Codex); DeepSeek remains opt-in.

On a GPU-less Slurm/Spur login node, install the Node prefix on shared storage,
export the same environment variables, and use:

```bash
CONFIG_PATH=example_configs/quickstart_deepseek_harness_mi355x.yaml
make slurm-smoke
make slurm-check-agents CONFIG="$CONFIG_PATH"
make slurm-run CONFIG="$CONFIG_PATH" RUN_ARGS="--run-suffix deepseek_smoke"
```

See [the Slurm guide](../../docs/how-to/slurm-run.md) for resource selection and
batch submission. The recorded MI355X checks
([PR #111](https://github.com/AMD-AGI/AgentKernelArena/pull/111): agent status,
correctness, timing and export results) used schema-v2 task packages that have
since been migrated to schema v3, with `reasoning_effort: high`,
`max_iterations: 1` and `timeout_seconds: 1200`. They do not qualify this
revision on schema-v3 tasks or measure the model quality or performance of the
current `max` / 9-version defaults. MI300, RDNA4, and multi-GPU runs remain
unverified on hardware.

Every task launch creates a fresh `.deepseek_harness-*` directory inside its
task workspace. It preserves the prompt, credential-free Cordis patch,
invocation settings, stdout/stderr logs, and a separate `home/` for upstream
sessions. In `limits` mode, `session-0001/`, `session-0002/`, and so on preserve
each session's prompt, logs, resume ID, and effective timeout without
overwriting earlier evidence. Retries create another task state directory and
home rather than reusing past runs.
Nonzero CLI exits raise an agent failure; in `limits` mode only after the
session could not be continued. A timeout raises `TimeoutError` in
`iterations` mode; in `limits` mode a session stopped at the time limit is the
normal end of the run. Arena
records `agent_execution` separately and independently evaluates any retained
candidate; a passing candidate does not turn a failed invocation into a completed
agent run. The shared task prompt and `ARENA_TASK_CONTEXT`,
`ARENA_VALIDATION_CONTEXT`, and `ARENA_EVAL_PHASE` environment variables reach
the CLI unchanged, including for a schema-v3 candidate that starts as an
unimplemented template. The prompt comes from the workspace's resolved
`config.yaml` (built by `src/prompt_builder.py`); task commands
(`python3 -m _aka_eval.evaluate ...`), the frozen baseline, final reports, and
exports remain owned by the shared framework.
Output captured by the adapter redacts the configured API key; upstream session
files are third-party artifacts and should be reviewed before sharing.

## Security and reproducibility review

- Runtime execution uses an installed, version-checked `dsh` binary with an
  argument list and file-backed stdin. The launcher does not invoke a shell,
  `npx`, install packages, clone repositories, or download plugins during a run.
  Installation is an explicit dependency setup step; npm packages are
  third-party code and the documented installation disables install hooks.
  Use a dedicated Node prefix containing only the runtime and required packages.
- Docker mounts that installation read-only and forwards only
  `DEEPSEEK_API_KEY` and `DEEPSEEK_BASE_URL` for explicitly selected DeepSeek
  runs. Secrets are forwarded by environment variable name, not embedded in
  Docker arguments, prompts, patches, or invocation metadata.
- Each task launch/retry gets a new `DSH_HOME`; only its own continuations reuse
  that home and exact session ID. Inherited `DSH_*` overrides are removed,
  OTel telemetry is disabled, and `session-log-deepseek.enabled` is false.
  Model requests still send the task context and tool results to the configured
  provider; the patch disables the additional session-log contribution.
- `danger-full-access` makes GPU compilation and tools noninteractive inside
  the existing Arena container. Like the other Arena integrations, this is
  privileged agent execution, not a security sandbox. Process-group cleanup
  stops ordinary tool descendants before returning to the evaluator, including
  after a normal parent exit. Tools that deliberately create a separate session
  remain outside that process-group boundary.

The upstream interface was inspected at commit
`ddefc45fbc7f8e46dd73185e68295696d1297887` and against the published packages for
the configured version. Relevant sources are the upstream
[CLI reference](https://github.com/deepseek-ai/deepseek-harness/blob/ddefc45fbc7f8e46dd73185e68295696d1297887/apps/cli/reference/README.md),
[DeepSeek provider](https://github.com/deepseek-ai/deepseek-harness/blob/ddefc45fbc7f8e46dd73185e68295696d1297887/packages/llm/llm-deepseek/README.md),
and [safety notice](https://github.com/deepseek-ai/deepseek-harness/blob/ddefc45fbc7f8e46dd73185e68295696d1297887/SAFETY.md).

Offline regression checks:

```bash
python3 -m pytest -q tests/test_deepseek_harness.py
make check-docker-runner
```

These checks exercise a local fake CLI and Docker argument construction, not
model quality, API access, GPU correctness, or performance. Validate those with
a Docker task run on compatible hardware before using results in a comparison.
