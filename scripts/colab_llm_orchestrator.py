#!/usr/bin/env python3
"""
Headless Google Colab Ollama Orchestrator & Endpoint Sync for agy-colab-llm-plugin.

Manages local GPU-tiered model config (data/colab_llm_config.json),
generates the hardened Ollama + FastAPI Bearer proxy + Cloudflare Tunnel /
Tailscale Serve execution payload for Colab, and syncs live endpoint URLs into
data/llm_endpoints.json (referencing COLAB_API_KEY via env var only).
"""

from __future__ import annotations

import json
import os
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "data" / "colab_llm_config.json"
DEFAULT_ENDPOINTS_PATH = REPO_ROOT / "data" / "llm_endpoints.json"

VALID_ENDPOINT_TRANSPORTS = {"cloudflare", "tailscale"}
VALID_KV_CACHE_TYPES = {"q8_0", "q4_0", "f16"}

DEFAULT_COLAB_LLM_CONFIG: dict[str, Any] = {
    "t4_models": ["ministral-3:8b", "nomic-embed-text:latest"],
    "l4_or_a100_models": [
        "ministral-3:14b",
        "qwen2.5-coder:14b",
        "nomic-embed-text:latest",
    ],
    "named_tunnel_hostname": "",
    "endpoint_transport": "cloudflare",
    "tailscale_hostname": "colab-llm",
    "tailscale_secret_name": "TS_AUTHKEY",
    "ollama_keep_alive": "30m",
    "ollama_context_length": 16384,
    "ollama_max_loaded_models": 2,
    "ollama_flash_attention": True,
    "ollama_kv_cache_type": "q8_0",
    "preferred_accelerator": "L4",
}


@dataclass
class ColabLLMConfig:
    """Local configuration for headless Colab Ollama serving."""

    t4_models: list[str] = field(
        default_factory=lambda: list(DEFAULT_COLAB_LLM_CONFIG["t4_models"])
    )
    l4_or_a100_models: list[str] = field(
        default_factory=lambda: list(DEFAULT_COLAB_LLM_CONFIG["l4_or_a100_models"])
    )
    named_tunnel_hostname: str = ""
    endpoint_transport: str = "cloudflare"
    tailscale_hostname: str = "colab-llm"
    tailscale_secret_name: str = "TS_AUTHKEY"
    ollama_keep_alive: str = "30m"
    ollama_context_length: int = 16384
    ollama_max_loaded_models: int = 2
    ollama_flash_attention: bool = True
    ollama_kv_cache_type: str = "q8_0"
    preferred_accelerator: str = "L4"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ColabLLMConfig:
        """Build a ColabLLMConfig from a JSON dict with safe defaults."""
        def _safe_int(val: Any, default: int, min_val: int = 1) -> int:
            if val is None or isinstance(val, bool):
                return default
            try:
                parsed = int(val)
                return parsed if parsed >= min_val else default
            except (TypeError, ValueError):
                return default

        transport = str(raw.get("endpoint_transport") or "cloudflare").strip().lower()
        if transport not in VALID_ENDPOINT_TRANSPORTS:
            transport = "cloudflare"
        kv_cache = str(raw.get("ollama_kv_cache_type") or "q8_0").strip().lower()
        if kv_cache not in VALID_KV_CACHE_TYPES:
            kv_cache = "q8_0"
        ts_host = str(raw.get("tailscale_hostname") or "").strip() or "colab-llm"
        ts_secret = str(raw.get("tailscale_secret_name") or "").strip() or "TS_AUTHKEY"
        named_host = str(raw.get("named_tunnel_hostname") or "").strip()
        keep_alive = str(raw.get("ollama_keep_alive") or "").strip() or "30m"
        accel = str(raw.get("preferred_accelerator") or "").strip().upper() or "L4"
        flash_raw = raw.get("ollama_flash_attention")
        flash_attn = True if flash_raw is None else bool(flash_raw)
        return cls(
            t4_models=list(raw.get("t4_models") or DEFAULT_COLAB_LLM_CONFIG["t4_models"]),
            l4_or_a100_models=list(
                raw.get("l4_or_a100_models")
                or DEFAULT_COLAB_LLM_CONFIG["l4_or_a100_models"]
            ),
            named_tunnel_hostname=named_host,
            endpoint_transport=transport,
            tailscale_hostname=ts_host,
            tailscale_secret_name=ts_secret,
            ollama_keep_alive=keep_alive,
            ollama_context_length=_safe_int(raw.get("ollama_context_length"), 16384, min_val=1024),
            ollama_max_loaded_models=_safe_int(raw.get("ollama_max_loaded_models"), 2, min_val=1),
            ollama_flash_attention=flash_attn,
            ollama_kv_cache_type=kv_cache,
            preferred_accelerator=accel,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        return {
            "t4_models": self.t4_models,
            "l4_or_a100_models": self.l4_or_a100_models,
            "named_tunnel_hostname": self.named_tunnel_hostname,
            "endpoint_transport": self.endpoint_transport,
            "tailscale_hostname": self.tailscale_hostname,
            "tailscale_secret_name": self.tailscale_secret_name,
            "ollama_keep_alive": self.ollama_keep_alive,
            "ollama_context_length": self.ollama_context_length,
            "ollama_max_loaded_models": self.ollama_max_loaded_models,
            "ollama_flash_attention": self.ollama_flash_attention,
            "ollama_kv_cache_type": self.ollama_kv_cache_type,
            "preferred_accelerator": self.preferred_accelerator,
        }


def load_colab_llm_config(path: Path = DEFAULT_CONFIG_PATH) -> ColabLLMConfig:
    """Load or initialize data/colab_llm_config.json without storing secrets."""
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        return ColabLLMConfig.from_dict(data)
    cfg = ColabLLMConfig()
    save_colab_llm_config(cfg, path)
    return cfg


def save_colab_llm_config(
    cfg: ColabLLMConfig, path: Path = DEFAULT_CONFIG_PATH
) -> Path:
    """Persist non-secret Colab LLM config to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    return path


def resolve_colab_api_key(env_var: str = "COLAB_API_KEY") -> tuple[str, bool]:
    """Return (api_key, was_ephemeral) from environment, generating one if unset."""
    existing = os.environ.get(env_var, "").strip()
    if existing:
        return existing, False
    return f"agy-colab-{secrets.token_urlsafe(24)}", True


def build_colab_bootstrap_script(
    cfg: ColabLLMConfig,
    api_key: str,
    tunnel_token: str = "",
    custom_models: Optional[list[str]] = None,
    tailscale_auth_key: str = "",
) -> str:
    """
    Generate a self-contained Python script for Colab execute_code.

    Features:
    - GPU VRAM check & GPU-tiered model selection (t4_models vs l4_or_a100_models)
    - Configurable Ollama tuning (context length, max loaded models, Flash Attention, KV cache)
    - FastAPI Bearer proxy on 127.0.0.1:11435 with hmac.compare_digest
    - Endpoint transport: Cloudflare Tunnel (Named or Quick) or Tailscale userspace networking
    - Endpoint verification loop and single-line 'AGY_COLAB_READY:{...}' JSON marker on stdout
    """
    payload_cfg = {
        "t4_models": custom_models if custom_models else cfg.t4_models,
        "l4_or_a100_models": custom_models if custom_models else cfg.l4_or_a100_models,
        "named_tunnel_hostname": cfg.named_tunnel_hostname,
        "endpoint_transport": cfg.endpoint_transport,
        "tailscale_hostname": cfg.tailscale_hostname,
        "tailscale_secret_name": cfg.tailscale_secret_name,
        "ollama_keep_alive": cfg.ollama_keep_alive,
        "ollama_context_length": cfg.ollama_context_length,
        "ollama_max_loaded_models": cfg.ollama_max_loaded_models,
        "ollama_flash_attention": cfg.ollama_flash_attention,
        "ollama_kv_cache_type": cfg.ollama_kv_cache_type,
        "api_key": api_key,
        "tunnel_token": tunnel_token,
        "tailscale_auth_key": tailscale_auth_key,
    }
    encoded_cfg = json.dumps(payload_cfg)

    return f'''import hmac, json, os, re, shutil, subprocess, time, urllib.request
import torch

CFG = json.loads({encoded_cfg!r})
if not torch.cuda.is_available():
    raise RuntimeError("No GPU attached to Colab runtime. Recreate runtime with T4/L4/A100.")

GPU_NAME = torch.cuda.get_device_name(0)
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
MODELS = CFG["l4_or_a100_models"] if VRAM_GB >= 18 else CFG["t4_models"]
print(f"[+] GPU: {{GPU_NAME}} ({{VRAM_GB:.1f}} GB) -> models: {{MODELS}}")

# 0. Pre-validate Tailscale auth key before installing packages or pulling models
ts_key = ""
if CFG.get("endpoint_transport") == "tailscale":
    ts_secret_name = CFG.get("tailscale_secret_name") or "TAILSCALE_AUTHKEY"
    ts_key = (CFG.get("tailscale_auth_key") or "").strip()
    if not ts_key:
        try:
            from google.colab import userdata
            for _cand in dict.fromkeys([ts_secret_name, "TAILSCALE_AUTHKEY", "TS_AUTHKEY"]):
                try:
                    _val = (userdata.get(_cand) or "").strip()
                except Exception:
                    _val = ""
                if _val:
                    ts_key = _val
                    break
        except Exception:
            ts_key = ""
    if not ts_key:
        raise RuntimeError(
            f"Tailscale transport selected but no auth key found. Set TAILSCALE_AUTHKEY or TS_AUTHKEY in mcp_config.json env or Colab Secrets."
        )

# 1. Install system deps, Ollama, and transport binary
subprocess.run(["bash", "-lc", "apt-get -qq update && apt-get -qq install -y pciutils zstd >/dev/null"], check=True)
if not shutil.which("ollama"):
    subprocess.run(["bash", "-lc", "curl -fsSL https://ollama.com/install.sh | sh >/dev/null"], check=True)
if CFG.get("endpoint_transport", "cloudflare") != "tailscale" and not os.path.exists("/usr/local/bin/cloudflared"):
    subprocess.run([
        "bash", "-lc",
        "wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /tmp/cloudflared.tmp && chmod +x /tmp/cloudflared.tmp && mv -f /tmp/cloudflared.tmp /usr/local/bin/cloudflared"
    ], check=True)
subprocess.run(["pip", "install", "-q", "fastapi", "uvicorn", "httpx"], check=True)

# 2. Start Ollama if not already listening
def _ollama_up():
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False

if not _ollama_up():
    env = os.environ.copy()
    env["OLLAMA_HOST"] = "127.0.0.1:11434"
    env["OLLAMA_KEEP_ALIVE"] = CFG["ollama_keep_alive"]
    env["OLLAMA_CONTEXT_LENGTH"] = str(CFG["ollama_context_length"])
    env["OLLAMA_MAX_LOADED_MODELS"] = str(CFG["ollama_max_loaded_models"])
    env["OLLAMA_FLASH_ATTENTION"] = "1" if CFG.get("ollama_flash_attention", True) else "0"
    env["OLLAMA_KV_CACHE_TYPE"] = CFG.get("ollama_kv_cache_type", "q8_0")
    subprocess.Popen(["ollama", "serve"], env=env, stdout=open("/tmp/ollama.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(30):
        if _ollama_up():
            break
        time.sleep(1)
    else:
        raise RuntimeError("Ollama failed to become healthy on 127.0.0.1:11434")

for m in MODELS:
    print(f"[*] Pulling {{m}}...")
    subprocess.run(["ollama", "pull", m], check=True)

# 3. Start hardened FastAPI Bearer proxy on 127.0.0.1:11435
proxy_code = """import hmac, os, httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

app = FastAPI()
API_KEY = os.environ["COLAB_API_KEY"]
client = httpx.AsyncClient(base_url="http://127.0.0.1:11434", timeout=None)

@app.api_route("/{{path:path}}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
async def proxy(request: Request, path: str):
    auth = request.headers.get("authorization", "")
    x_api_key = request.headers.get("x-api-key", "")
    bearer_ok = auth.startswith("Bearer ") and hmac.compare_digest(auth[7:], API_KEY)
    header_ok = bool(x_api_key) and hmac.compare_digest(x_api_key, API_KEY)
    if not (bearer_ok or header_ok):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    headers = {{k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length", "authorization", "x-api-key")}}
    body = await request.body()
    req = client.build_request(method=request.method, url=f"/{{path}}", params=request.query_params, headers=headers, content=body)
    resp = await client.send(req, stream=True)
    resp_headers = {{k: v for k, v in resp.headers.items() if k.lower() not in ("content-encoding", "transfer-encoding", "content-length")}}
    return StreamingResponse(resp.aiter_raw(), status_code=resp.status_code, headers=resp_headers, background=BackgroundTask(resp.aclose))
"""
with open("/content/proxy.py", "w") as f:
    f.write(proxy_code)

subprocess.run(["pkill", "-f", "uvicorn proxy:app"], check=False)
proxy_env = os.environ.copy()
proxy_env["COLAB_API_KEY"] = CFG["api_key"]
subprocess.Popen(["uvicorn", "proxy:app", "--app-dir", "/content", "--host", "127.0.0.1", "--port", "11435"], env=proxy_env, stdout=open("/tmp/proxy.log", "w"), stderr=subprocess.STDOUT)
time.sleep(2)

# 4. Expose 127.0.0.1:11435 via Tailscale or Cloudflare Tunnel
if CFG.get("endpoint_transport") == "tailscale":
    if not shutil.which("tailscaled"):
        subprocess.run(["bash", "-lc", "curl -fsSL https://tailscale.com/install.sh | sh >/dev/null"], check=True)
    ts_sock = "/tmp/tailscaled.sock"
    subprocess.run(["pkill", "-f", "tailscaled"], check=False)
    if os.path.exists(ts_sock):
        os.remove(ts_sock)
    subprocess.Popen(
        ["tailscaled", "--tun=userspace-networking", "--state=mem:", f"--socket={{ts_sock}}"],
        stdout=open("/tmp/tailscaled.log", "w"),
        stderr=subprocess.STDOUT,
    )
    for _ in range(15):
        if os.path.exists(ts_sock):
            break
        time.sleep(1)
    else:
        raise RuntimeError("tailscaled failed to create /tmp/tailscaled.sock")
    ts_host = (CFG.get("tailscale_hostname") or "colab-llm").strip() or "colab-llm"
    up_proc = subprocess.run(
        ["tailscale", f"--socket={{ts_sock}}", "up", f"--authkey={{ts_key}}", f"--hostname={{ts_host}}", "--accept-routes=false"],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=30,
        check=False,
    )
    if up_proc.returncode != 0:
        err_detail = (up_proc.stderr or up_proc.stdout or "").strip()[:300]
        raise RuntimeError(f"tailscale up failed (exit {{up_proc.returncode}}): {{err_detail}}")
    serve_https_ok = False
    try:
        serve_https = subprocess.run(
            ["tailscale", f"--socket={{ts_sock}}", "serve", "--bg", "11435"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
        serve_https_ok = serve_https.returncode == 0
    except subprocess.TimeoutExpired:
        serve_https_ok = False
    status_proc = subprocess.run(
        ["tailscale", f"--socket={{ts_sock}}", "status", "--json"],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=15,
        check=True,
    )
    ts_status = json.loads(status_proc.stdout)
    dns_name = ((ts_status.get("Self") or {{}}).get("DNSName") or "").rstrip(".")
    if serve_https_ok and dns_name:
        tunnel_mode = "tailscale-https"
        public_url = f"https://{{dns_name}}"
    else:
        subprocess.run(
            ["tailscale", f"--socket={{ts_sock}}", "serve", "--bg", "--tcp", "11435", "tcp://127.0.0.1:11435"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=15,
            check=True,
        )
        ip_proc = subprocess.run(
            ["tailscale", f"--socket={{ts_sock}}", "ip", "-4"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=15,
            check=True,
        )
        ip_lines = [ln.strip() for ln in ip_proc.stdout.splitlines() if ln.strip()]
        if not ip_lines:
            raise RuntimeError("tailscale ip -4 returned no IPv4 address")
        ts_ip = ip_lines[0]
        tunnel_mode = "tailscale-tcp"
        public_url = f"http://{{ts_ip}}:11435"
    verify_url = "http://127.0.0.1:11435/v1/models"
else:
    subprocess.run(["pkill", "-f", "cloudflared tunnel"], check=False)
    cf_log_path = "/tmp/cloudflared.log"
    if CFG["tunnel_token"] and CFG["named_tunnel_hostname"]:
        tunnel_mode = "named"
        subprocess.Popen(["cloudflared", "tunnel", "--no-autoupdate", "run", "--token", CFG["tunnel_token"]], stdout=open(cf_log_path, "w"), stderr=subprocess.STDOUT)
        host = CFG["named_tunnel_hostname"].removeprefix("https://").removeprefix("http://").rstrip("/")
        public_url = f"https://{{host}}"
    else:
        tunnel_mode = "quick"
        subprocess.Popen(["cloudflared", "tunnel", "--url", "http://127.0.0.1:11435", "--no-autoupdate"], stdout=open(cf_log_path, "w"), stderr=subprocess.STDOUT)
        public_url = None
        for _ in range(30):
            time.sleep(1)
            if os.path.exists(cf_log_path):
                m = re.search(r"https://[a-zA-Z0-9-]+\\.trycloudflare\\.com", open(cf_log_path).read())
                if m:
                    public_url = m.group(0)
                    break
        if not public_url:
            raise RuntimeError("Cloudflare Quick Tunnel failed to return a URL")
    verify_url = f"{{public_url}}/v1/models"

base_url = f"{{public_url}}/v1"

# 5. Verify endpoint with retry loop (fixes DNS/startup race)
live_models = []
last_err = None
for attempt in range(12):
    try:
        req = urllib.request.Request(verify_url, headers={{"Authorization": f"Bearer {{CFG['api_key']}}"}})
        with urllib.request.urlopen(req, timeout=10) as resp:
            live_models = [m["id"] for m in json.loads(resp.read().decode()).get("data", [])]
        last_err = None
        break
    except Exception as exc:
        last_err = str(exc)
        time.sleep(3)

if last_err:
    raise RuntimeError(f"Endpoint verification failed after retries: {{last_err}}")

result = {{
    "base_url": base_url,
    "gpu_name": GPU_NAME,
    "vram_gb": round(VRAM_GB, 1),
    "models": live_models,
    "tunnel_mode": tunnel_mode,
}}
print("AGY_COLAB_READY:" + json.dumps(result))
'''


def parse_colab_ready_output(stdout_text: str) -> Optional[dict[str, Any]]:
    """Extract the AGY_COLAB_READY JSON payload from Colab stdout."""
    marker = "AGY_COLAB_READY:"
    for line in stdout_text.splitlines():
        if marker in line:
            raw_json = line.split(marker, 1)[1].strip()
            return json.loads(raw_json)
    return None


def sync_llm_endpoint(
    base_url: str,
    model: str,
    models: Optional[list[str]] = None,
    endpoint_name: str = "colab-ollama",
    api_key_env: str = "COLAB_API_KEY",
    endpoints_path: Path = DEFAULT_ENDPOINTS_PATH,
    runtime_name: str = "",
    session_name: str = "",
) -> Path:
    """
    Upsert the Colab LLM endpoint in data/llm_endpoints.json.

    Never writes raw API keys; stores only the environment variable name.
    """
    if endpoints_path.is_file():
        data = json.loads(endpoints_path.read_text(encoding="utf-8"))
    else:
        data = {"endpoints": []}

    endpoints = list(data.get("endpoints", []))
    entry: dict[str, Any] = {
        "name": endpoint_name,
        "enabled": True,
        "base_url": base_url.rstrip("/"),
        "api_key_env": api_key_env,
        "model": model,
        "models": models or [model],
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if runtime_name:
        entry["runtime_name"] = runtime_name
    if session_name:
        entry["session_name"] = session_name

    updated = False
    for idx, ep in enumerate(endpoints):
        if ep.get("name") == endpoint_name:
            endpoints[idx] = entry
            updated = True
            break
    if not updated:
        endpoints.insert(0, entry)

    data["endpoints"] = endpoints
    endpoints_path.parent.mkdir(parents=True, exist_ok=True)
    endpoints_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return endpoints_path


def deactivate_llm_endpoint(
    endpoint_name: str = "colab-ollama",
    endpoints_path: Path = DEFAULT_ENDPOINTS_PATH,
) -> None:
    """Mark the Colab LLM endpoint disabled and clear active runtime metadata."""
    if not endpoints_path.is_file():
        return
    data = json.loads(endpoints_path.read_text(encoding="utf-8"))
    changed = False
    for ep in data.get("endpoints", []):
        if ep.get("name") == endpoint_name:
            ep["enabled"] = False
            ep.pop("runtime_name", None)
            ep.pop("session_name", None)
            ep["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            changed = True
    if changed:
        endpoints_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def get_synced_colab_endpoint(
    endpoint_name: str = "colab-ollama",
    endpoints_path: Path = DEFAULT_ENDPOINTS_PATH,
) -> Optional[dict[str, Any]]:
    """Return the currently configured Colab endpoint from data/llm_endpoints.json."""
    if not endpoints_path.is_file():
        return None
    data = json.loads(endpoints_path.read_text(encoding="utf-8"))
    for ep in data.get("endpoints", []):
        if ep.get("name") == endpoint_name:
            return ep
    return None


async def check_endpoint_health(
    base_url: str,
    api_key: str,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Probe <base_url>/models with Bearer auth and measure latency."""
    url = base_url.rstrip("/") + "/models"
    t0 = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.get(
                url, headers={"Authorization": f"Bearer {api_key}"}
            )
        latency_ms = round((time.monotonic() - t0) * 1000, 1)
        if resp.status_code != 200:
            return {
                "healthy": False,
                "status_code": resp.status_code,
                "latency_ms": latency_ms,
                "error": resp.text[:300],
                "models": [],
            }
        payload = resp.json()
        models = [m.get("id", "") for m in payload.get("data", []) if m.get("id")]
        return {
            "healthy": True,
            "status_code": 200,
            "latency_ms": latency_ms,
            "models": models,
        }
    except Exception as exc:
        return {
            "healthy": False,
            "status_code": 0,
            "latency_ms": round((time.monotonic() - t0) * 1000, 1),
            "error": str(exc),
            "models": [],
        }
