"""Cargo workspace builder and supervised service launcher behind ./launch.sh."""

from __future__ import annotations

import argparse
from collections import deque
import json
import pathlib
import signal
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


def cargo_unit_count() -> int:
    rc, out = run_capture(["cargo", "metadata", "--format-version=1"], timeout=20)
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
        exts=(".rs", ".cu", ".cuh", ".toml", ".lock"),
    )
    if not args.rebuild and all_exist and min(p.stat().st_mtime for p in bin_paths) >= src_mtime:
        tot_mib = sum(p.stat().st_size for p in bin_paths) / (1024 * 1024)
        stg.status, stg.frac, model.active_frac = "cached", 1.0, 1.0
        model.active_title = f"Cargo Workspace ({args.profile})"
        model.active_detail = f"6 binaries up-to-date ({tot_mib:.1f} MiB total)"
        panel.draw(model)
        return target_dir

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
            if now - last_draw >= 0.08:
                panel.draw(model)
                last_draw = now
        elif reason == "compiler-message":
            rendered = msg.get("message", {}).get("rendered")
            if rendered:
                diags.extend(rendered.splitlines())

    rc = proc.wait()
    err_thr.join(timeout=2)
    if rc != 0:
        stg.status = "failed"
        panel.draw(model)
        raise RuntimeError("cargo build failed:\n" + "\n".join(diags))

    stg.status, stg.frac, model.active_frac = "done", 1.0, 1.0
    stg.elapsed = time.monotonic() - t0
    model.active_detail = f"Built 6 {args.profile} binaries in {stg.elapsed:.1f}s"
    panel.draw(model)
    return target_dir


def http_ready(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=0.4) as resp:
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
    port = args.port if args.port is not None else (8080 if args.serve else 1234)
    base_url = f"http://{args.host}:{port}"
    if args.serve:
        exe = str(target_dir / "infernix-serve")
        cmd = [exe, args.serve, "--host", args.host, "--port", str(port), *extra]
        probe_url = f"{base_url}/health"
        routes = "/v1/chat/completions · /v1/responses · /v1/messages · /v1/decide"
        target_lbl = f"infernix-serve ({args.serve})"
    else:
        exe = str(target_dir / "infernix-launcher")
        cmd = [exe, "--host", args.host, "--port", str(port), "--serve", str(target_dir / "infernix-serve")]
        if args.no_browser:
            cmd.append("--no-browser")
        if args.data_dir:
            cmd.extend(["--data-dir", args.data_dir])
        cmd.extend(extra)
        probe_url = f"{base_url}/launcher/api/session"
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
    streaming_live = threading.Event()

    def pump() -> None:
        assert proc.stdout is not None
        for ln in proc.stdout:
            clean = ln.rstrip("\n")
            if streaming_live.is_set():
                print(clean, flush=True)
            else:
                logs.append(clean)

    threading.Thread(target=pump, daemon=True).start()
    stop_requested = False

    def handle_sig(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True
        if proc.poll() is None:
            proc.terminate()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    timeout_s = 60.0 if args.serve else 30.0
    while True:
        if stop_requested:
            proc.wait(timeout=5)
            return 0
        if proc.poll() is not None:
            stg.status = "failed"
            panel.draw(model)
            raise RuntimeError(f"server exited early (code {proc.returncode}):\n" + "\n".join(logs))
        if http_ready(probe_url):
            break
        elapsed = time.monotonic() - t0
        if elapsed > timeout_s:
            proc.terminate()
            stg.status = "failed"
            panel.draw(model)
            raise RuntimeError(
                f"timed out after {timeout_s:.0f}s waiting for {probe_url}:\n" + "\n".join(logs)
            )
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

    for ln in logs:
        print(ln, flush=True)
    streaming_live.set()
    try:
        rc = proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        rc = proc.wait(timeout=5)
    return 0 if stop_requested else rc


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(
        prog="./launch.sh",
        description="Pretty Infernix launcher with live truecolor progress bars.",
    )
    p.add_argument("--serve", metavar="MODEL", help="Launch infernix-serve MODEL instead of infernix-launcher")
    p.add_argument("--host", default="127.0.0.1", help="Bind host address (default: 127.0.0.1)")
    p.add_argument("--port", type=int, help="Bind port (default: 1234 launcher, 8080 serve)")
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
