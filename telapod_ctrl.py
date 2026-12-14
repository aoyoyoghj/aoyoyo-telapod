#!/usr/bin/env python3
r"""
Standalone Aoyoyo TelaPod Controller (strictly inside D:\aoyoyo-telapod\).
NEVER touches D:\AI AGENT HERMES\bin\ configs and NEVER touches protected pods.
Subcommands:
  up      : Deploy TelaPod (RTX PRO 4500 SE), wait for SSH + models, save active_telapod.json (keeps pod alive)
  status  : Show active TelaPod status + RunPod balance
  down    : Stop + Terminate ONLY the TelaPod in active_telapod.json
"""
import argparse
import json
import pathlib
import subprocess
import sys
import time
import tomllib
import urllib.request
from datetime import datetime

TELAPOD_ROOT = pathlib.Path(r"D:\aoyoyo-telapod")
RUNPOD_TOML = pathlib.Path(r"D:\AI AGENT HERMES\.runpod\config.toml")
STATE_FILE = TELAPOD_ROOT / "active_telapod.json"
SSH_KEY = TELAPOD_ROOT / ".bench_ssh" / "id_ed25519"
SSH_PUB = TELAPOD_ROOT / ".bench_ssh" / "id_ed25519.pub"

IMAGE_NAME = "ghcr.io/aoyoyoghj/aoyoyo-telapod:latest"
GPU_IDS = [
    "NVIDIA RTX PRO 4500 Blackwell Server Edition",
    "NVIDIA RTX PRO 4500 Blackwell",
]
MIN_BALANCE_USD = 1.50
PROTECTED_POD_IDS = {"4ctv5kmr8ugl98"}


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def load_key() -> str:
    data = tomllib.loads(RUNPOD_TOML.read_text(encoding="utf-8"))
    k = data.get("apikey") or data.get("api_key") or ""
    if not k:
        for v in data.values():
            if isinstance(v, dict) and ("apikey" in v or "api_key" in v):
                k = v.get("apikey") or v.get("api_key")
    return k


def rp_gql(api_key: str, query: str, variables=None) -> dict:
    payload = {"query": query}
    if variables is not None:
        payload["variables"] = variables
    req = urllib.request.Request(
        f"https://api.runpod.io/graphql?api_key={api_key}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    if res.get("errors"):
        raise RuntimeError(f"RunPod GraphQL error: {res['errors']}")
    return res.get("data", {})


def get_balance(api_key: str) -> float:
    me = rp_gql(api_key, "{ myself { clientBalance } }").get("myself", {})
    return float(me.get("clientBalance") or 0.0)


def ssh_run(ip: str, port: int, cmd: str, timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "ssh", "-i", str(SSH_KEY), "-p", str(port),
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=NUL",
            "-o", "ConnectTimeout=15",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=4",
            "-o", "BatchMode=yes",
            f"root@{ip}", cmd,
        ],
        capture_output=True, text=True, timeout=timeout,
    )


def get_pod_ssh(api_key: str, pod_id: str):
    q = """
    query($id: String!) {
      pod(input: { podId: $id }) {
        id desiredStatus
        runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort type } }
      }
    }
    """
    pod = rp_gql(api_key, q, {"id": pod_id}).get("pod") or {}
    rt = pod.get("runtime")
    if not rt:
        return None, None, None
    for p in rt.get("ports") or []:
        if p.get("privatePort") == 22 and p.get("isIpPublic"):
            return p.get("ip"), int(p.get("publicPort")), rt.get("uptimeInSeconds", 0)
    return None, None, rt.get("uptimeInSeconds", 0)


def stop_terminate(api_key: str, pod_id: str) -> None:
    if not pod_id:
        return
    if pod_id in PROTECTED_POD_IDS:
        raise RuntimeError(f"REFUSING to touch protected pod {pod_id}")
    try:
        log(f"podStop({pod_id})...")
        rp_gql(api_key, f'mutation {{ podStop(input: {{ podId: "{pod_id}" }}) {{ id desiredStatus }} }}')
        time.sleep(2)
    except Exception as e:
        log(f"WARN podStop: {e}")
    try:
        log(f"podTerminate({pod_id})...")
        rp_gql(api_key, f'mutation {{ podTerminate(input: {{ podId: "{pod_id}" }}) }}')
    except Exception as e:
        log(f"WARN podTerminate: {e}")


def wait_http_ready(http_url: str, timeout_sec: int = 180) -> bool:
    t0 = time.perf_counter()
    url = f"{http_url.rstrip('/')}/v1/models"
    while time.perf_counter() - t0 < timeout_sec:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(5)
    return False


def cmd_up(mode: str = "nvfp4a8", start_server: bool = True) -> int:
    api_key = load_key()
    bal = get_balance(api_key)
    log(f"BALANCE [pre-deploy]: ${bal:.2f} (guard=${MIN_BALANCE_USD:.2f})")
    if bal < MIN_BALANCE_USD:
        raise RuntimeError(f"Balance ${bal:.2f} < ${MIN_BALANCE_USD:.2f}")

    ckpt = "aoyoyo_h3_v2_nvfp4.safetensors" if mode in ("nvfp4", "nvfp4a8") else "aoyoyo_h3_v2_int8.safetensors"
    pubkey = SSH_PUB.read_text(encoding="utf-8").strip()
    mutation = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id name desiredStatus costPerHr machine { gpuDisplayName }
      }
    }
    """
    pod_id, gpu_name, cph = None, None, 0.72
    pod_name = f"telapod-{mode}-{datetime.now().strftime('%H%M')}"
    for gpu_id in GPU_IDS:
        for cloud_type in ("SECURE", "ALL"):
            try:
                log(f"Deploying {IMAGE_NAME} ({mode}, server={start_server}) on {gpu_id} ({cloud_type})...")
                data = rp_gql(api_key, mutation, {
                    "input": {
                        "cloudType": cloud_type,
                        "gpuCount": 1,
                        "gpuTypeId": gpu_id,
                        "name": pod_name,
                        "imageName": IMAGE_NAME,
                        "containerDiskInGb": 50,
                        "volumeInGb": 60,
                        "volumeMountPath": "/workspace",
                        "ports": "8765/http,22/tcp",
                        "startSsh": True,
                        "env": [
                            {"key": "MODELS", "value": "h3core,aoyoyoh3"},
                            {"key": "TELA_QUANT_DIT", "value": mode},
                            {"key": "TELA_QUANT_TEXT", "value": "nvfp4"},
                            {"key": "TELA_QUANT_VAE", "value": "int8"},
                            {"key": "TELA_AUTO_QUANTIZE", "value": "true" if mode in ("nvfp4", "nvfp4a8") else "false"},
                            {"key": "TELA_CHECKPOINT", "value": ckpt},
                            {"key": "START_SERVER", "value": "true" if start_server else "false"},
                            {"key": "PUBLIC_KEY", "value": pubkey},
                        ],
                    }
                })
                pod = data.get("podFindAndDeployOnDemand")
                if pod and pod.get("id"):
                    pod_id = pod["id"]
                    gpu_name = (pod.get("machine") or {}).get("gpuDisplayName") or gpu_id
                    cph = float(pod.get("costPerHr") or 0.72)
                    break
            except Exception as e:
                log(f"Deploy failed ({gpu_id}/{cloud_type}): {e}")
        if pod_id:
            break
    if not pod_id:
        raise RuntimeError("Could not deploy TelaPod")

    log(f"DEPLOYED: id={pod_id} gpu={gpu_name} cost=${cph}/hr")
    t0 = time.perf_counter()
    ip, port = None, None
    try:
        while True:
            bal = get_balance(api_key)
            if bal < MIN_BALANCE_USD:
                raise RuntimeError(f"Low balance ${bal:.2f}")
            ip, port, uptime = get_pod_ssh(api_key, pod_id)
            if ip and port:
                try:
                    r = ssh_run(ip, port, "echo SSH_OK", timeout=15)
                    if r.returncode == 0 and "SSH_OK" in r.stdout:
                        log(f"SSH READY at {ip}:{port} in {time.perf_counter()-t0:.1f}s")
                        break
                except Exception:
                    pass
            if uptime is None and (time.perf_counter() - t0) > 300:
                raise TimeoutError("Pod runtime null > 300s")
            time.sleep(8)

        state = {
            "pod_id": pod_id,
            "name": pod_name,
            "mode": mode,
            "checkpoint": ckpt,
            "start_server": start_server,
            "gpu": gpu_name,
            "cost_per_hr": cph,
            "ip": ip,
            "ssh_port": port,
            "http_url": f"https://{pod_id}-8765.proxy.runpod.net",
            "deployed_at": datetime.now().isoformat(),
        }
        STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
        log(f"STATE SAVED: {STATE_FILE}")

        # Wait for models (+ NVFP4 auto-quantize if enabled)
        last_bal = time.perf_counter()
        while True:
            if time.perf_counter() - last_bal >= 60:
                bal = get_balance(api_key)
                log(f"BALANCE [models]: ${bal:.2f}")
                if bal < MIN_BALANCE_USD:
                    raise RuntimeError(f"Low balance ${bal:.2f}")
                last_bal = time.perf_counter()
            try:
                r = ssh_run(ip, port, "cat /tmp/aoyoyo_telapod_models_status.json 2>/dev/null || echo '{}'", timeout=30)
                st = json.loads((r.stdout or "").strip() or "{}")
            except Exception as e:
                log(f"WARN ssh poll: {e}")
                time.sleep(15)
                continue
            status = st.get("status", "pending")
            nvfp4_ready = st.get("nvfp4_ready")
            log(f"MODELS: {status} ({st.get('completed_files',0)}/{st.get('total_files',0)}) nvfp4={nvfp4_ready} elapsed={time.perf_counter()-t0:.0f}s")
            if status == "ready" and (mode not in ("nvfp4", "nvfp4a8") or nvfp4_ready is not None):
                log(f"MODELS READY in {time.perf_counter()-t0:.1f}s.")
                break
            if status == "error":
                raise RuntimeError(f"Model download error: {st}")
            time.sleep(15)

        if start_server:
            log(f"Waiting for tela serve HTTP API ({state['http_url']}/v1/models)...")
            if not wait_http_ready(state["http_url"], timeout_sec=180):
                raise TimeoutError("tela serve /v1/models did not become ready within 180s")
            log(f"TELA SERVE READY! Total boot={time.perf_counter()-t0:.1f}s. Pod kept ALIVE as requested.")
        else:
            log(f"READY (SSH-only)! Total boot={time.perf_counter()-t0:.1f}s. Pod kept ALIVE as requested.")
        return 0
    except Exception:
        stop_terminate(api_key, pod_id)
        raise


def cmd_down() -> int:
    if not STATE_FILE.exists():
        log("No active_telapod.json found.")
        return 0
    st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    pid = st.get("pod_id")
    api_key = load_key()
    stop_terminate(api_key, pid)
    STATE_FILE.unlink(missing_ok=True)
    pods = rp_gql(api_key, "{ myself { clientBalance pods { id name desiredStatus } } }").get("myself", {})
    log(f"CLEANED UP! balance=${float(pods.get('clientBalance') or 0):.2f} | remaining_pods={pods.get('pods')}")
    return 0


def cmd_status() -> int:
    api_key = load_key()
    me = rp_gql(api_key, "{ myself { clientBalance pods { id name desiredStatus costPerHr } } }").get("myself", {})
    print(json.dumps({
        "balance": me.get("clientBalance"),
        "pods": me.get("pods"),
        "active_telapod_state": json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.exists() else None,
    }, indent=2))
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["up", "status", "down"])
    p.add_argument("--mode", default="nvfp4a8", choices=["nvfp4a8", "nvfp4", "int8"])
    p.add_argument("--no-server", action="store_true", help="Disable tela serve (SSH CLI mode only)")
    args = p.parse_args()
    if args.action == "up":
        return cmd_up(mode=args.mode, start_server=not args.no_server)
    if args.action == "down":
        return cmd_down()
    return cmd_status()


if __name__ == "__main__":
    sys.exit(main())
