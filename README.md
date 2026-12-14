# agy-colab-llm-plugin

An [Antigravity](https://antigravity.google) MCP plugin and interactive MCP App dashboard for provisioning headless Google Colab GPU runtimes (`T4`, `L4`, `A100`), serving Ollama or Hugging Face GGUF models behind a Bearer-authenticated OpenAI-compatible proxy, and exposing them over **Cloudflare Tunnel** or **Tailscale Serve**.

---

## Features

- **Headless Colab GPU Orchestration** — Provision, list, execute code on, purge, and tear down Google Colab `T4` / `L4` / `A100` runtimes directly via Google's hosted Colab MCP endpoint (`https://colaboratory.googleapis.com/mcp`) with automatic `gcloud` ADC OAuth token refresh.
- **Interactive MCP App Dashboard** — Built-in Antigravity side-pane UI (`ui://agy-colab-llm/dashboard.html`) with:
  - Non-blocking background startup & 3-second phase polling
  - One-click **Start**, **Remove & Restart** (purges orphaned runtimes automatically), and **Stop / Purge** controls
  - Curated **Ollama Official** & live **Hugging Face GGUF (`hf.co/...`)** model search and GPU-tiered model selectors
  - Ollama performance tuning (`OLLAMA_CONTEXT_LENGTH`, `OLLAMA_KV_CACHE_TYPE`, `OLLAMA_FLASH_ATTENTION`, `OLLAMA_MAX_LOADED_MODELS`, `OLLAMA_KEEP_ALIVE`)
  - Inline configuration cheatsheet and live endpoint health/model checks
- **Hardened OpenAI-Compatible Endpoint** — Runs Ollama bound to `127.0.0.1:11434` behind a FastAPI reverse proxy (`127.0.0.1:11435`) enforcing constant-time `Authorization: Bearer <COLAB_API_KEY>` authentication on `/v1/*` routes.
- **Flexible Transport Options** — Expose the authenticated endpoint via:
  - **Cloudflare Quick Tunnel** (zero config, ephemeral HTTPS URL)
  - **Cloudflare Named Tunnel** (fixed public HTTPS hostname via `CLOUDFLARE_TUNNEL_TOKEN`)
  - **Tailscale Serve** (private tailnet HTTPS URL via userspace networking + `TAILSCALE_AUTHKEY` / `TS_AUTHKEY`)
- **Zero Secrets on Disk** — `data/colab_llm_config.json` and `data/llm_endpoints.json` store configuration and live metadata only (`api_key_env: "COLAB_API_KEY"`), never raw keys or tokens.

---

## Architecture

```text
Antigravity Host (Stdio MCP + MCP App UI)
        │
        ▼
scripts/colab_mcp_bridge.py  ◄──►  scripts/colab_dashboard.html (ui://agy-colab-llm/dashboard.html)
        │  (Auto-refreshing gcloud ADC OAuth + x-goog-user-project)
        ▼
Google Colab Hosted MCP (https://colaboratory.googleapis.com/mcp)
        │  (Executes generated bootstrap from scripts/colab_llm_orchestrator.py)
        ▼
Colab GPU Runtime (T4 / L4 / A100)
  ├── Ollama (127.0.0.1:11434) — pulls configured Ollama / hf.co GGUF models
  ├── FastAPI Bearer Proxy (127.0.0.1:11435) — validates Authorization: Bearer <COLAB_API_KEY>
  └── Transport — Cloudflare Tunnel (Quick/Named) OR Tailscale Serve (userspace tailscaled)
        │
        ▼
OpenAI-Compatible Endpoint (https://<host>/v1)  ──►  Synced to data/llm_endpoints.json
```

---

## Repository Layout

| Path | Description |
| --- | --- |
| `plugin.json` | Antigravity plugin manifest |
| `mcp_config.example.json` | Template MCP server configuration (copy to `mcp_config.json`, gitignored) |
| `scripts/colab_mcp_bridge.py` | Stdio MCP server, `ColabAuthManager`, Colab MCP client, and MCP App backend |
| `scripts/colab_llm_orchestrator.py` | Config schema, Colab bootstrap script generator, endpoint sync, and health probe |
| `scripts/colab_dashboard.html` | Interactive MCP App dashboard UI |
| `data/colab_llm_config.json` | Default GPU-tiered model lists, Ollama tuning, and transport settings |
| `docs/LLM_SERVER_CHEATSHEET.md` | GPU VRAM budgets, quantization guide, transport setup, and LiteLLM / Open WebUI wiring |
| `tests/test_colab_mcp_bridge.py` | Offline unit tests (no live Colab or network access required) |

---

## Prerequisites

1. **Python 3.11+**
2. **Google Cloud SDK (`gcloud`)** installed and available in `PATH`
3. A **Google Cloud project** with the `serviceUsageConsumer` role (used as the quota project for Colab MCP requests) and a Google account with Colab access (Colab Pro/Pro+ recommended for `L4` / `A100` GPUs)
4. **Application Default Credentials (ADC)** with the Colaboratory OAuth scope:

```bash
gcloud auth application-default login \
  --scopes="https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/colaboratory"

gcloud auth application-default set-quota-project YOUR_GCP_PROJECT_ID
```

---

## Installation & Setup

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/<your-username>/agy-colab-llm-plugin.git
cd agy-colab-llm-plugin

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

*(Or with [`uv`](https://docs.astral.sh/uv/): `uv venv && uv pip install -r requirements.txt`)*

### 2. Configure the Antigravity Plugin

Create or symlink the plugin directory under `~/.gemini/config/plugins/agy-colab-llm-plugin` (or copy `plugin.json` and `mcp_config.example.json` as `mcp_config.json`), then fill in your local paths and environment variables:

```bash
cp mcp_config.example.json mcp_config.json
chmod 600 mcp_config.json
```

Edit `mcp_config.json`:

```json
{
  "mcpServers": {
    "agy-colab-llm-plugin": {
      "command": "/absolute/path/to/agy-colab-llm-plugin/.venv/bin/python3",
      "args": [
        "/absolute/path/to/agy-colab-llm-plugin/scripts/colab_mcp_bridge.py"
      ],
      "env": {
        "PYTHONPATH": "/absolute/path/to/agy-colab-llm-plugin",
        "COLAB_QUOTA_PROJECT": "your-gcp-project-id",
        "COLAB_API_KEY": "replace-with-a-strong-random-api-key",
        "CLOUDFLARE_TUNNEL_TOKEN": "",
        "TAILSCALE_AUTHKEY": ""
      }
    }
  }
}
```

Restart or enable **`agy-colab-llm-plugin`** in Antigravity's **Customizations** tab.

---

## Environment Variables

| Variable | Required | Description |
| --- | --- | --- |
| `COLAB_QUOTA_PROJECT` | Recommended | GCP project ID sent as `x-goog-user-project` (falls back to `gcloud config get-value project`). |
| `COLAB_API_KEY` | Recommended | Bearer token required by the Colab FastAPI proxy. If omitted, an ephemeral key is generated per session. |
| `CLOUDFLARE_TUNNEL_TOKEN` | Optional | Cloudflare Named Tunnel token (used when `endpoint_transport` is `"cloudflare"` and `named_tunnel_hostname` is set). |
| `TAILSCALE_AUTHKEY` / `TS_AUTHKEY` | Optional | Reusable + ephemeral Tailscale auth key (used when `endpoint_transport` is `"tailscale"`). Can also be stored in Colab Secrets. |

---

## MCP Tools Reference

### Agent-Facing Tools
| Tool | Description |
| --- | --- |
| `open_colab_dashboard` | Opens the interactive **AGY Colab LLM** MCP App dashboard (`aux_pane` / `global`). |
| `colab_list_runtime_specs` | Lists available Colab GPU/TPU/CPU runtime specs for the authenticated account. |
| `colab_list_runtimes` | Lists active Colab runtimes. |
| `colab_create_runtime` | Provisions a new Colab runtime (`T4`, `L4`, `A100`, etc.). |
| `colab_delete_runtime` | Terminates a Colab runtime to stop compute unit usage. |
| `colab_create_session` | Creates a Python execution session on an active runtime. |
| `colab_execute_code` | Runs Python code inside a headless Colab session. |
| `colab_start_ollama_server` | End-to-end synchronous start of a Colab GPU runtime + Ollama + Bearer proxy + tunnel/Tailscale. |
| `colab_check_llm_health` | Probes `/health` and `/v1/models` on the currently synced endpoint. |

### Dashboard App-Only Tools
- `app_get_dashboard_state` — Returns config, model catalog, live endpoint, active job phase, and health.
- `app_check_health` — Refreshes endpoint health check.
- `app_update_model_lists` — Persists GPU-tiered model lists, Ollama tuning, and transport settings to `data/colab_llm_config.json`.
- `app_search_hf_models` — Searches public Hugging Face GGUF repositories for native Ollama `hf.co/...` pulls.
- `app_start_server` — Launches non-blocking runtime provisioning and startup in the background.
- `app_stop_runtime` — Cancels in-flight startup, purges active/orphaned Colab runtimes, and deactivates `data/llm_endpoints.json`.
- `app_restart_runtime` — Purges all active/orphaned runtimes and provisions a fresh GPU runtime.

---

## Configuration & Client Integration

See [docs/LLM_SERVER_CHEATSHEET.md](docs/LLM_SERVER_CHEATSHEET.md) for:
- GPU VRAM budgets and recommended coding models (`T4`, `L4`, `A100`)
- Ollama tuning parameters and quantization tradeoffs (`Q4_K_M`, `IQ4_XS`, `Q8_0`)
- Cloudflare Tunnel vs. Tailscale Serve setup
- Connecting **LiteLLM** and **Open WebUI** to your live Colab endpoint

---

## Development & Testing

Install dev dependencies and run the offline unit test suite:

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v
```

---

## Security Notes

- `mcp_config.json`, `.env`, and `data/llm_endpoints.json` are excluded via `.gitignore`.
- Never commit `COLAB_API_KEY`, `CLOUDFLARE_TUNNEL_TOKEN`, or `TAILSCALE_AUTHKEY` to version control.
- Use **Reusable + Ephemeral** auth keys for Tailscale so terminated Colab runtimes auto-expire from your tailnet.

---

## License

[MIT](LICENSE)
