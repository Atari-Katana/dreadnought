"""Cargo workspace builder and supervised service launcher behind ./launch.sh."""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from launch_probes import (
    BINARIES,
    ROOT,
    newest_mtime,
    probe_gpu_stats,
    read_workspace_version,
    run_capture,
    stage_probe,
    stage_verify,
    stage_webui,
)
from launch_tui import DashModel, LivePanel, StageState, Style
from launch_tuning import SCRIPTS_TUNING


def cargo_unit_count() -> int:
    rc, out = run_capture(
        ["cargo", "metadata", "--format-version=1"],
        timeout=SCRIPTS_TUNING.cargo_metadata_timeout_secs,
    )
    if rc != 0 or not out:
        return 120
    try:
        data = json.loads(out)
        return max(16, len(data.get("resolve", {}).get("nodes", [])))
    except json.JSONDecodeError:
        return 120


def stage_build(
    panel: LivePanel, model: DashModel, stg: StageState, args: argparse.Namespace
) -> pathlib.Path:
    t0 = time.monotonic()
    prof_dir = "release" if args.profile == "release" else "debug"
    target_dir = ROOT / "target" / prof_dir
    bin_paths = [target_dir / b for b in BINARIES]
    all_exist = all(p.is_file() for p in bin_paths)

    if args.no_build:
        if not all_exist:
            missing = [p.name for p in bin_paths if not p.is_file()]
            raise RuntimeError(
                f"Missing binaries under {target_dir} (--no-build): {', '.join(missing)}"
            )
        tot_mib = sum(p.stat().st_size for p in bin_paths) / (1024 * 1024)
        stg.status, stg.frac, model.active_frac = "cached", 1.0, 1.0
        model.active_title = f"Cargo Workspace ({args.profile})"
        model.active_detail = f"Skipped build (--no-build · {tot_mib:.1f} MiB)"
        panel.draw(model)
        return target_dir

    src_mtime = newest_mtime(
        [ROOT / "Cargo.toml", ROOT / "Cargo.lock", ROOT / "crates", ROOT / "apps"],
        exts=(".rs", ".cu", ".cuh", ".toml", ".lock", ".html"),
    )
    stamp = target_dir / ".launch-build.stamp"
    built_mtime = max(
        min(p.stat().st_mtime for p in bin_paths) if all_exist else 0.0,
        stamp.stat().st_mtime if stamp.is_file() else 0.0,
    )
    if not args.rebuild and all_exist and built_mtime >= src_mtime:
        tot_mib = sum(p.stat().st_size for p in bin_paths) / (1024 * 1024)
        stg.status, stg.frac, model.active_frac = "cached", 1.0, 1.0
        model.active_title = f"Cargo Workspace ({args.profile})"
        model.active_detail = f"6 binaries up-to-date ({tot_mib:.1f} MiB total)"
        panel.draw(model)
        return target_dir

    t_before = time.time()
    stg.status = "active"
    model.active_title = f"Compiling Cargo ({args.profile})"
    model.active_detail = "Resolving dependency graph..."
    model.spark_label = "crates/s"
    total_units = cargo_unit_count()
    panel.draw(model)

    cmd = ["cargo", "build", "--workspace", "--bins", "--message-format=json-render-diagnostics"]
    if args.profile == "release":
        cmd.insert(2, "--release")
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.stdout is not None
    seen: set[str] = set()
    win_times: deque[float] = deque(maxlen=40)
    diags: deque[str] = deque(maxlen=40)

    def read_stderr() -> None:
        assert proc.stderr is not None
        for ln in proc.stderr:
            diags.append(ln.rstrip())

    err_thr = threading.Thread(target=read_stderr, daemon=True)
    err_thr.start()
    last_draw = 0.0
    for line in proc.stdout:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        reason = msg.get("reason")
        if reason == "compiler-artifact":
            pkg = msg.get("package_id", "crate")
            name = msg.get("target", {}).get("name", pkg)
            seen.add(f"{pkg}::{name}")
            now = time.monotonic()
            win_times.append(now)
            while win_times and now - win_times[0] > 3.0:
                win_times.popleft()
            rate = len(win_times) / max(0.35, min(3.0, now - t0))
            model.spark_samples.append(rate)
            frac = min(0.98, len(seen) / total_units)
            stg.frac, model.active_frac = frac, frac
            model.active_detail = f"Compiled {name} ({len(seen)}/{total_units} units)"
            if now - last_draw >= (SCRIPTS_TUNING.build_redraw_interval_ms / 1000.0):
                panel.draw(model)
                last_draw = now
        elif reason == "compiler-message":
            rendered = msg.get("message", {}).get("rendered")
            if rendered:
                diags.extend(rendered.splitlines())

    rc = proc.wait()
    err_thr.join(timeout=2)
    if rc != 0:
        model.spark_samples.clear()
        model.spark_label = ""
        stg.status = "failed"
        panel.draw(model)
        raise RuntimeError("cargo build failed:\n" + "\n".join(diags))

    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(f"{t_before}\n", encoding="utf-8")
    os.utime(stamp, (t_before, t_before))
    model.spark_samples.clear()
    model.spark_label = ""
    stg.status, stg.frac, model.active_frac = "done", 1.0, 1.0
    stg.elapsed = time.monotonic() - t0
    model.active_detail = f"Built 6 {args.profile} binaries in {stg.elapsed:.1f}s"
    panel.draw(model)
    return target_dir


def format_url_host(host: str) -> str:
    stripped = host.strip()
    if ":" in stripped and not stripped.startswith("["):
        return f"[{stripped}]"
    return stripped


def probe_url_host(host: str) -> str:
    stripped = host.strip()
    if stripped in ("", "0.0.0.0"):
        return "127.0.0.1"
    if stripped in ("::", "[::]"):
        return "[::1]"
    return format_url_host(stripped)


def check_port_available(host: str, port: int) -> None:
    try:
        infos = socket.getaddrinfo(host, port, socket.AF_UNSPEC, socket.SOCK_STREAM, 0, socket.AI_PASSIVE)
    except socket.gaierror as exc:
        raise RuntimeError(f"invalid --host '{host}': {exc}") from exc
    last_err: OSError | None = None
    for family, socktype, proto, _, sockaddr in infos:
        s = socket.socket(family, socktype, proto)
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(sockaddr)
            return
        except OSError as exc:
            last_err = exc
        finally:
            s.close()
    raise RuntimeError(
        f"port {port} on {host} is already in use ({last_err}); stop the existing service or pass --port"
    )


def has_cli_flag(extra: list[str], flag: str) -> bool:
    prefix = f"{flag}="
    return any(arg == flag or arg.startswith(prefix) for arg in extra)


def resolve_user_path(raw: str, caller_cwd: pathlib.Path, fallback_root: pathlib.Path | None = None) -> pathlib.Path:
    p = pathlib.Path(raw).expanduser()
    if p.is_absolute():
        return p
    cand_cwd = (caller_cwd / p).resolve()
    if cand_cwd.exists() or fallback_root is None:
        return cand_cwd
    cand_root = (fallback_root / p).resolve()
    return cand_root if cand_root.exists() else cand_cwd


def stop_child(
    proc: subprocess.Popen[str], timeout_s: float = SCRIPTS_TUNING.stop_child_timeout_secs
) -> int:
    if proc.poll() is not None:
        return proc.returncode
    proc.terminate()
    try:
        return proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        return proc.wait(timeout=5)


def http_ready(url: str) -> bool:
    try:
        with urllib.request.urlopen(
            url, timeout=SCRIPTS_TUNING.http_ready_probe_timeout_secs
        ) as resp:
            return 200 <= resp.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def stage_launch(
    panel: LivePanel,
    model: DashModel,
    stg: StageState,
    target_dir: pathlib.Path,
    args: argparse.Namespace,
    extra: list[str],
) -> int:
    t0 = time.monotonic()
    stg.status = "active"
    model.spark_samples.clear()
    model.spark_label = ""
    caller_cwd = pathlib.Path.cwd()
    port = args.port if args.port is not None else (1337 if args.serve else 1234)
    check_port_available(args.host, port)
    base_url = f"http://{format_url_host(args.host)}:{port}"
    probe_base = f"http://{probe_url_host(args.host)}:{port}"
    if args.serve:
        exe = str(target_dir / "infernix-serve")
        if args.serve == "__DEFAULT__":
            env_def = os.environ.get("INFERNIX_DEFAULT_MODEL", "").strip()
            if env_def and env_def.lower() != "none":
                default_art = resolve_user_path(env_def, caller_cwd, ROOT)
            else:
                def_name = "Qwen3.5-9B-nvfp4.infernix"
                def_sub = "Qwen3.5-9B"
                home = pathlib.Path.home()
                cands = [
                    ROOT / "models" / def_name,
                    ROOT / "models" / def_sub / def_name,
                    home / "models" / def_name,
                    home / "models" / def_sub / def_name,
                    home / ".infernix-launcher" / "models" / def_name,
                    home / ".infernix-launcher" / "models" / def_sub / def_name,
                ]
                default_art = next((c for c in cands if c.is_file()), home / "models" / def_name)
            if not default_art.is_file():
                raise RuntimeError(f"Default model artifact missing: {default_art}")
            cmd = [exe, str(default_art), "--host", args.host, "--port", str(port)]
            if default_art.name == def_name:
                for flag, val in (
                    ("--kv-dtype", "fp8"),
                    ("--max-context", "4096"),
                    ("--kv-capacity", "4096"),
                    ("--prefill-chunk", "256"),
                ):
                    if not has_cli_flag(extra, flag):
                        cmd.extend([flag, val])
            cmd.extend(extra)
            target_lbl = f"infernix-serve ({default_art.name})"
        else:
            serve_art = resolve_user_path(args.serve, caller_cwd, ROOT)
            if not serve_art.is_file():
                raise RuntimeError(f"Model artifact not found: {serve_art}")
            cmd = [exe, str(serve_art), "--host", args.host, "--port", str(port), *extra]
            target_lbl = f"infernix-serve ({serve_art.name})"
        probe_url = f"{probe_base}/health"
        routes = "/v1/chat/completions · /v1/responses · /v1/messages · /v1/decide"
    else:
        exe = str(target_dir / "infernix-launcher")
        cmd = [exe, "--host", args.host, "--port", str(port), "--serve", str(target_dir / "infernix-serve")]
        if args.no_browser:
            cmd.append("--no-browser")
        if args.data_dir:
            cmd.extend(["--data-dir", str(resolve_user_path(args.data_dir, caller_cwd))])
        cmd.extend(extra)
        probe_url = f"{probe_base}/launcher/api/session"
        routes = "WebUI Dashboard · /launcher/api/* · /v1/* proxy"
        target_lbl = "infernix-launcher supervisor"

    model.active_title = "Starting Service & Waiting for Readiness"
    model.active_detail = f"Spawning {pathlib.Path(exe).name} on {base_url}..."
    panel.draw(model)

    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    logs: deque[str] = deque(maxlen=120)
    log_lock = threading.Lock()
    streaming_live = False

    def pump() -> None:
        assert proc.stdout is not None
        for ln in proc.stdout:
            clean = ln.rstrip("\n")
            with log_lock:
                if streaming_live:
                    print(clean, flush=True)
                else:
                    logs.append(clean)

    pump_thr = threading.Thread(target=pump, daemon=True)
    pump_thr.start()
    stop_requested = False

    def handle_sig(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    try:
        timeout_s = (
            SCRIPTS_TUNING.serve_ready_timeout_secs
            if args.serve
            else SCRIPTS_TUNING.launcher_ready_timeout_secs
        )
        while True:
            if stop_requested:
                stop_child(proc)
                return 0
            if proc.poll() is not None:
                pump_thr.join(timeout=1.5)
                stg.status = "failed"
                panel.draw(model)
                with log_lock:
                    tail = "\n".join(logs)
                raise RuntimeError(f"server exited early (code {proc.returncode}):\n{tail}")
            if http_ready(probe_url):
                break
            elapsed = time.monotonic() - t0
            if elapsed > timeout_s:
                stop_child(proc)
                pump_thr.join(timeout=1.5)
                stg.status = "failed"
                panel.draw(model)
                with log_lock:
                    tail = "\n".join(logs)
                raise RuntimeError(f"timed out after {timeout_s:.0f}s waiting for {probe_url}:\n{tail}")
            frac = min(0.95, 0.15 + 0.80 * (elapsed / min(timeout_s, 10.0)))
            stg.frac, model.active_frac = frac, frac
            model.active_detail = f"Probing {probe_url} ({elapsed * 1000:.0f} ms)..."
            panel.draw(model)
            time.sleep(0.12)

        probe_gpu_stats(model)
        stg.status, stg.frac, model.active_frac = "done", 1.0, 1.0
        stg.elapsed = time.monotonic() - t0
        model.active_title = "Service Operational"
        model.active_detail = f"HTTP 200 OK on {probe_url}"
        model.ready_info = {
            "url": base_url,
            "pid": str(proc.pid),
            "elapsed": f"{stg.elapsed * 1000:.0f} ms",
            "target": target_lbl,
            "routes": routes,
        }
        panel.draw(model, force_log=True)
        panel.close()

        with log_lock:
            for ln in logs:
                print(ln, flush=True)
            logs.clear()
            streaming_live = True
        while proc.poll() is None:
            if stop_requested:
                stop_child(proc)
                return 0
            time.sleep(0.1)
        pump_thr.join(timeout=1.5)
        return 0 if stop_requested else proc.returncode
    except KeyboardInterrupt:
        stop_child(proc)
        return 0
    finally:
        if proc.poll() is None:
            stop_child(proc)


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(
        prog="./launch.sh",
        description="Pretty Infernix launcher with live truecolor progress bars.",
    )
    p.add_argument(
        "--serve",
        nargs="?",
        const="__DEFAULT__",
        metavar="MODEL",
        help="Launch infernix-serve (defaults to Qwen3.5-9B) instead of infernix-launcher",
    )
    p.add_argument("--host", default="127.0.0.1", help="Bind host address (default: 127.0.0.1)")
    p.add_argument("--port", type=int, help="Bind port (default: 1234 launcher, 1337 serve)")
    p.add_argument("--profile", choices=("release", "dev"), default="release", help="Cargo profile")
    p.add_argument("--rebuild", action="store_true", help="Force WebUI and Cargo rebuild")
    p.add_argument("--no-build", action="store_true", help="Skip WebUI and Cargo builds")
    p.add_argument("--no-browser", action="store_true", help="Pass --no-browser to infernix-launcher")
    p.add_argument("--data-dir", help="Pass --data-dir DIR to infernix-launcher")
    p.add_argument("--check-only", action="store_true", help="Run Stages 1-4 checks and exit without serving")
    known, extra = p.parse_known_args(argv)
    if extra and extra[0] == "--":
        extra = extra[1:]
    return known, extra


def main() -> int:
    args, extra = parse_args(sys.argv[1:])
    st = Style()
    model = DashModel(
        version=read_workspace_version(),
        mode_label="serve" if args.serve else "launcher",
        profile=args.profile,
        stages=[
            StageState("probe", "PROBE"),
            StageState("webui", "WEBUI"),
            StageState("build", "BUILD"),
            StageState("verify", "VERIFY"),
            StageState("launch", "LAUNCH"),
        ],
    )
    panel = LivePanel(st)
    try:
        stage_probe(panel, model, model.stages[0])
        stage_webui(panel, model, model.stages[1], args.no_build, args.rebuild)
        target_dir = stage_build(panel, model, model.stages[2], args)
        stage_verify(panel, model, model.stages[3], target_dir)
        if args.check_only:
            model.stages[4].status = "cached"
            model.stages[4].frac = 1.0
            model.active_title = "All Checks Passed (--check-only)"
            model.active_detail = f"Ready to launch from {target_dir}"
            panel.draw(model, force_log=True)
            return 0
        return stage_launch(panel, model, model.stages[4], target_dir, args, extra)
    except Exception as exc:
        panel.close()
        print(f"\nlaunch error: {exc}", file=sys.stderr)
        return 1
    finally:
        panel.close()


if __name__ == "__main__":
    raise SystemExit(main())
