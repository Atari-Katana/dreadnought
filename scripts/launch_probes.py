"""Hardware/toolchain probes, WebUI bundle check, and binary verification for launch.sh."""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import time

from launch_tui import DashModel, LivePanel, StageState
from launch_tuning import SCRIPTS_TUNING

ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARIES = (
    "infernix",
    "infernix-serve",
    "infernix-launcher",
    "infernix-perplexity",
    "infernix-certify",
    "infernix-tools",
)


def read_workspace_version() -> str:
    txt = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    m = re.search(r'(?m)^\s*version\s*=\s*"([^"]+)"', txt)
    return m.group(1) if m else "0.1.0"


def run_capture(
    cmd: list[str], cwd: pathlib.Path | None = None, timeout: int = SCRIPTS_TUNING.probe_timeout_secs
) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd or ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return 1, ""


def probe_gpu_stats(model: DashModel) -> None:
    rc, out = run_capture(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit",
            "--format=csv,noheader,nounits",
        ]
    )
    if rc != 0 or not out:
        model.hw.gpu_name = "unavailable (no nvidia-smi)"
        return
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    if len(parts) < 8:
        return
    model.hw.gpu_name = parts[0]
    model.hw.driver = parts[1]
    for attr, raw in (
        ("vram_used_mib", parts[2]),
        ("vram_total_mib", parts[3]),
        ("gpu_util", parts[4]),
        ("gpu_temp", parts[5]),
        ("power_w", parts[6]),
        ("power_lim_w", parts[7]),
    ):
        try:
            setattr(model.hw, attr, float(raw))
        except ValueError:
            pass


def newest_mtime(paths: list[pathlib.Path], exts: tuple[str, ...] | None = None) -> float:
    latest = 0.0
    for base in paths:
        if base.is_file():
            latest = max(latest, base.stat().st_mtime)
        elif base.is_dir():
            for p in base.rglob("*"):
                if p.is_file() and (exts is None or p.suffix in exts):
                    latest = max(latest, p.stat().st_mtime)
    return latest


def stage_probe(panel: LivePanel, model: DashModel, stg: StageState) -> None:
    t0 = time.monotonic()
    stg.status = "active"
    model.active_title = "Probing Toolchain & Hardware"

    def step(frac: float, msg: str) -> None:
        stg.frac = frac
        model.active_frac = frac
        model.active_detail = msg
        panel.draw(model)

    step(0.10, "Checking rustc & cargo...")
    _, r_out = run_capture(["rustc", "--version"])
    model.hw.rustc = r_out or "rustc unavailable"
    _, c_out = run_capture(["cargo", "--version"])
    model.hw.cargo = c_out or "cargo"

    step(0.35, "Checking nvcc / CUDA toolchain...")
    nvcc_bin = shutil.which("nvcc") or str(pathlib.Path.home() / ".local/cuda-13.4/bin/nvcc")
    rc_nv, nv_out = run_capture([nvcc_bin, "--version"])
    m = re.search(r"release\s+([\d.]+,\s*V[\d.]+)", nv_out) if rc_nv == 0 else None
    model.hw.nvcc = f"CUDA {m.group(1)}" if m else "NVRTC runtime only"

    step(0.60, "Querying NVIDIA GPU telemetry...")
    probe_gpu_stats(model)

    step(0.80, "Reading /proc/meminfo & CPU cores...")
    model.hw.cpu_cores = os.cpu_count() or 1
    try:
        mem: dict[str, int] = {}
        for ln in pathlib.Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            k, v = ln.split(":", 1)
            mem[k] = int(v.strip().split()[0])
        tot = mem.get("MemTotal", 0)
        avail = mem.get("MemAvailable", mem.get("MemFree", 0))
        model.hw.ram_total_gib = tot / (1024 * 1024)
        model.hw.ram_used_gib = max(0, tot - avail) / (1024 * 1024)
    except OSError:
        pass

    sv = os.statvfs(ROOT)
    tot_b = sv.f_blocks * sv.f_frsize
    free_b = sv.f_bavail * sv.f_frsize
    model.hw.disk_total_gib = tot_b / (1024**3)
    model.hw.disk_used_gib = max(0, tot_b - free_b) / (1024**3)

    stg.status = "done"
    stg.frac = 1.0
    stg.elapsed = time.monotonic() - t0
    model.active_frac = 1.0
    model.active_detail = f"{model.hw.gpu_name} · {model.hw.rustc}"
    panel.draw(model)


def stage_webui(
    panel: LivePanel, model: DashModel, stg: StageState, no_build: bool, rebuild: bool
) -> None:
    t0 = time.monotonic()
    asset = ROOT / "apps/infernix-launcher/assets/index.html"
    web = ROOT / "apps/infernix-launcher/web"
    if no_build:
        if not asset.is_file():
            raise RuntimeError("WebUI bundle missing and --no-build was set")
        stg.status, stg.frac, model.active_frac = "cached", 1.0, 1.0
        model.active_title = "WebUI Asset"
        model.active_detail = f"Using existing bundle ({asset.stat().st_size / 1024:.1f} KiB)"
        panel.draw(model)
        return

    src_mtime = newest_mtime(
        [
            web / "src",
            web / "index.html",
            web / "package.json",
            web / "package-lock.json",
            web / "tsconfig.json",
            web / "vite.config.ts",
        ]
    )
    if not rebuild and asset.is_file() and asset.stat().st_mtime >= src_mtime:
        stg.status, stg.frac, model.active_frac = "cached", 1.0, 1.0
        model.active_title = "WebUI Asset"
        model.active_detail = f"Bundle fresh ({asset.stat().st_size / 1024:.1f} KiB)"
        panel.draw(model)
        return

    if not shutil.which("npm"):
        if asset.is_file():
            stg.status, stg.frac, model.active_frac = "cached", 1.0, 1.0
            model.active_detail = "npm missing; reusing existing embedded WebUI"
            panel.draw(model)
            return
        raise RuntimeError("npm is required to build WebUI bundle")

    stg.status = "active"
    model.active_title = "Building React WebUI Bundle"
    model.active_detail = "Running vite build..."
    model.active_frac = 0.25
    panel.draw(model)

    if not (web / "node_modules").is_dir():
        rc, out = run_capture(
            ["npm", "ci", "--no-audit", "--no-fund"],
            cwd=web,
            timeout=SCRIPTS_TUNING.webui_npm_timeout_secs,
        )
        if rc != 0:
            raise RuntimeError(f"npm ci failed:\n{out}")
    stg.frac, model.active_frac = 0.55, 0.55
    panel.draw(model)

    rc, out = run_capture(
        ["npm", "run", "build"],
        cwd=web,
        timeout=SCRIPTS_TUNING.webui_npm_timeout_secs,
    )
    if rc != 0:
        raise RuntimeError(f"npm run build failed:\n{out}")
    dist = web / "dist/index.html"
    if not dist.is_file():
        raise RuntimeError("WebUI build succeeded but dist/index.html was not produced")
    asset.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dist, asset)
    stg.status, stg.frac, model.active_frac = "done", 1.0, 1.0
    stg.elapsed = time.monotonic() - t0
    model.active_detail = f"Built embedded WebUI ({asset.stat().st_size / 1024:.1f} KiB)"
    panel.draw(model)


def stage_verify(
    panel: LivePanel, model: DashModel, stg: StageState, target_dir: pathlib.Path
) -> None:
    t0 = time.monotonic()
    stg.status = "active"
    model.active_title = "Verifying 6 Workspace Binaries"
    model.bins = [(b, "pending", 0.0) for b in BINARIES]
    panel.draw(model)

    for idx, name in enumerate(BINARIES):
        p = target_dir / name
        mib = p.stat().st_size / (1024 * 1024) if p.is_file() else 0.0
        model.bins[idx] = (name, "run", mib)
        model.active_detail = f"Checking {name} --help..."
        panel.draw(model)
        rc, out = (
            run_capture([str(p), "--help"], timeout=SCRIPTS_TUNING.verify_help_timeout_secs)
            if p.is_file()
            else (1, "missing")
        )
        if rc != 0:
            model.bins[idx] = (name, "fail", mib)
            stg.status = "failed"
            panel.draw(model)
            raise RuntimeError(f"binary verification failed for {p}: {out}")
        model.bins[idx] = (name, "ok", mib)
        frac = (idx + 1) / len(BINARIES)
        stg.frac, model.active_frac = frac, frac
        panel.draw(model)

    stg.status, stg.frac = "done", 1.0
    stg.elapsed = time.monotonic() - t0
    model.active_detail = f"All {len(BINARIES)} binaries verified in {stg.elapsed:.2f}s"
    panel.draw(model)
