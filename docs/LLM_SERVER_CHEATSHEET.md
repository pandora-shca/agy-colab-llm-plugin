# Colab LLM Server Configuration Cheatsheet

Quick reference for tuning Ollama, choosing models from Ollama Official Library or Hugging Face GGUF, switching between Cloudflare Tunnel and Tailscale Serve, and wiring LiteLLM + Open WebUI.

---

## 1. GPU VRAM Budgets & Recommended Presets

| Colab GPU | VRAM | Best Single Coding Model | Recommended Tuning |
|---|---|---|---|
| **T4** | 16 GB | `qwen2.5-coder:14b` (~9 GB) or `qwen3-vl:8b` (~6 GB) | `16384` ctx, `q8_0` KV, Flash Attention ON, `max_loaded_models: 1` |
| **L4** | 24 GB | `qwen3-coder:30b` (~19 GB MoE, 3.3B active) or `devstral-small-2:24b` (~15 GB) | `32768` ctx, `q8_0` KV, Flash Attention ON, `max_loaded_models: 1` |
| **A100** | 40 / 80 GB | `qwen2.5-coder:32b` (~20 GB) or `hf.co/unsloth/Qwen3-32B-GGUF:Q4_K_M` | `65536` ctx, `q8_0` or `f16` KV, Flash Attention ON, `max_loaded_models: 1–2` |

> **Rule of thumb:** Keep ~3–5 GB of VRAM free above the model weights for KV cache + CUDA overhead. If you see OOM or slow CPU offload, lower `ollama_context_length` or switch `ollama_kv_cache_type` from `q8_0` to `q4_0`.

---

## 2. Adjustable Parameters (`data/colab_llm_config.json`)

All fields below can be edited directly from the **AGY Colab LLM** dashboard and saved to `data/colab_llm_config.json` (never stores secrets):

| Parameter | Default | Options / Examples | What It Controls |
|---|---|---|---|
| `preferred_accelerator` | `"L4"` | `"T4"`, `"L4"`, `"A100"` | Default GPU requested when starting or restarting Colab. |
| `t4_models` | `["qwen2.5-coder:1.5b", "qwen3-vl:8b"]` | List of Ollama or `hf.co/...` tags | Models pulled when GPU VRAM is `< 18 GB`. |
| `l4_or_a100_models` | `["qwen3-coder:30b"]` | List of Ollama or `hf.co/...` tags | Models pulled when GPU VRAM is `>= 18 GB`. |
| `ollama_context_length` | `32768` | `8192`, `16384`, `32768`, `65536` | Sets `OLLAMA_CONTEXT_LENGTH` (max prompt + response tokens). |
| `ollama_kv_cache_type` | `"q8_0"` | `"q8_0"`, `"q4_0"`, `"f16"` | Sets `OLLAMA_KV_CACHE_TYPE`. `q8_0` cuts KV VRAM ~50% with negligible quality loss; `q4_0` cuts ~75% for long contexts; `f16` is full precision. |
| `ollama_flash_attention` | `true` | `true` / `false` | Sets `OLLAMA_FLASH_ATTENTION` (`1`/`0`). **Must be enabled** for `q8_0`/`q4_0` KV cache quantization. |
| `ollama_max_loaded_models` | `1` | `1`, `2`, `3` | Sets `OLLAMA_MAX_LOADED_MODELS`. Keep at `1` for 24B–32B models on L4 so Ollama never evicts/reloads weights. |
| `ollama_keep_alive` | `"30m"` | `"15m"`, `"30m"`, `"60m"`, `"-1"` | Sets `OLLAMA_KEEP_ALIVE` (`-1` keeps weights loaded indefinitely). |
| `endpoint_transport` | `"cloudflare"` | `"cloudflare"`, `"tailscale"` | Selects how `127.0.0.1:11435` (FastAPI Bearer proxy) is exposed. |
| `named_tunnel_hostname` | `""` | e.g. `"colab-llm.yourdomain.com"` | Used with `CLOUDFLARE_TUNNEL_TOKEN` for a fixed Cloudflare URL; leave empty for Quick Tunnel. |
| `tailscale_hostname` | `"colab-llm"` | Any valid Tailnet hostname | Tailscale node name (`https://<hostname>.<tailnet>.ts.net/v1`). |
| `tailscale_secret_name` | `"TAILSCALE_AUTHKEY"` | Colab Secret key name | Fallback Colab Secret name checked alongside `TAILSCALE_AUTHKEY` / `TS_AUTHKEY` when not in MCP env. |

---

## 3. Model Repositories & Quantization Tradeoffs

### Ollama Official Library
- Standard tags pulled directly from `ollama.com/library`, e.g.:
  - `qwen3-coder:30b` (MoE 30B, 3.3B active — very fast on L4)
  - `devstral-small-2:24b` (Dense 24B agentic coder)
  - `qwen2.5-coder:32b` (Dense 32B coder — tight on L4, ideal on A100)
  - `qwen2.5-coder:14b`, `deepseek-r1:14b`, `qwen3-vl:8b`

### Hugging Face GGUF (`hf.co/...`)
Ollama natively pulls any public GGUF repository from Hugging Face using:
```text
hf.co/<org>/<repo>:<quant>
```
Examples:
- `hf.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M`
- `hf.co/unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF:Q4_K_M`
- `hf.co/bartowski/Qwen2.5-Coder-32B-Instruct-GGUF:Q4_K_M`

**Quantization guide:**
- **`Q4_K_M`** (default): Best quality-to-VRAM sweet spot for 14B–32B models.
- **`IQ4_XS` / `Q3_K_M`**: Fits larger models or 64K context on 24 GB L4 with slight quality drop.
- **`Q8_0`**: Near-lossless (~2x size of Q4_K_M) — best for 8B–14B models on L4 or 32B on A100.

Use the dashboard's **Model Repository & Selector** → **Hugging Face GGUF (hf.co)** → **Fetch** to search live GGUF repos sorted by downloads.

---

## 4. Endpoint Transport: Tailscale vs Cloudflare Tunnel

Both transports sit in front of the hardened FastAPI Bearer proxy (`127.0.0.1:11435`, requiring `Authorization: Bearer <COLAB_API_KEY>`).

### Tailscale Serve (Recommended for Private Tailnet / LiteLLM)
- **Pros:** Private to your tailnet, stable hostname (`https://colab-llm.<tailnet>.ts.net/v1`), avoids Cloudflare Quick Tunnel disconnects (`Error 530 / 1033`).
- **How it works in Colab:** Uses `tailscaled --tun=userspace-networking --state=mem:` (since Colab containers lack `/dev/net/tun`) + `tailscale serve --bg 11435` (HTTPS via MagicDNS, with automatic TCP `:11435` fallback if HTTPS Serve is disabled on your tailnet).
- **Auth setup:** Generate a **Reusable + Ephemeral** auth key in the Tailscale Admin Console and set `TAILSCALE_AUTHKEY` or `TS_AUTHKEY` in `~/.gemini/config/plugins/agy-colab-llm-plugin/mcp_config.json` (`env`) or in Colab Secrets.

### Cloudflare Tunnel
- **Quick Tunnel (default):** Zero config, emits a temporary `https://<random>.trycloudflare.com/v1` URL. URL changes on every restart and may drop after idle periods.
- **Named Tunnel:** Set `CLOUDFLARE_TUNNEL_TOKEN` in `mcp_config.json` (`env`) and `named_tunnel_hostname` in the dashboard for a fixed public HTTPS URL.

---

## 5. Runtime Recovery (`Remove & Restart`)

If Colab returns `Precondition check failed.` (caused by an orphaned runtime hitting Colab's concurrent-runtime limit):
1. Click **Remove & Restart** in the **AGY Colab LLM** dashboard.
2. This cancels any stuck startup job, queries `list_runtimes`, deletes **all** active/orphaned runtimes on the account, deactivates `data/llm_endpoints.json`, and immediately provisions a fresh GPU runtime.

---

## 6. Wiring LiteLLM & Open WebUI (Docker / Podman on Same Host)

### Step A: Add Colab Model in LiteLLM Admin UI (`:4000`)
1. Go to **Models → Add Model**.
2. **Provider:** `OpenAI-Compatible Endpoints` (`openai`).
3. **Model Name (Custom):** `openai/qwen3-coder:30b` (or `openai/<your-model-tag>`).
4. **API Base:** Paste the `Base URL` from the dashboard (must end in `/v1`).
5. **API Key:** Paste your `COLAB_API_KEY` from `mcp_config.json`.
6. Click **Test Connect** → **Add Model**.

### Step B: Connect Open WebUI to LiteLLM (Same Host Container)
In Open WebUI → **Admin Panel → Settings → Connections → OpenAI API**:
- **URL:**
  - If both containers share a container network: `http://litellm:4000/v1`
  - If running on separate networks on the same host: `http://host.docker.internal:4000/v1` (Docker), `http://host.containers.internal:4000/v1` (Podman), or `http://<tailscale-host-ip>:4000/v1`
- **API Key:** Your LiteLLM Master Key or Virtual Key (`sk-...`).
- Save and refresh — your Colab model appears automatically in Open WebUI's model picker.
