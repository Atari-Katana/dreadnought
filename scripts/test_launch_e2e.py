#!/usr/bin/env python3
"""Comprehensive end-to-end verification suite for ./launch.sh."""

from __future__ import annotations

import fcntl
import os
import pathlib
import pty
import re
import select
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import termios
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
LAUNCH = str(ROOT / "launch.sh")
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_cmd(args: list[str], cwd: pathlib.Path | None = None, timeout: int = 30) -> tuple[int, str]:
    env = os.environ.copy()
    env["NO_COLOR"] = "1"
    p = subprocess.run(
        [LAUNCH, *args],
        cwd=cwd or ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
        env=env,
    )
    return p.returncode, p.stdout


def test_help() -> None:
    rc, out = run_cmd(["--help"])
    assert rc == 0, f"--help failed: {out}"
    assert "--check-only" in out and "--serve" in out


def test_check_only_cached_and_no_spark_leak() -> None:
    rc1, out1 = run_cmd(["--check-only"])
    assert rc1 == 0, f"first --check-only failed:\n{out1}"
    rc2, out2 = run_cmd(["--check-only"])
    assert rc2 == 0, f"second --check-only failed:\n{out2}"
    assert "BUILD cached" in out2, f"expected BUILD cached on second run:\n{out2}"
    assert "crates/s" not in out2, f"sparkline leaked into cached --check-only:\n{out2}"


def test_pty_narrow_and_wide() -> None:
    for cols in (80, 110):
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, cols, 0, 0))
        env = os.environ.copy()
        env.pop("NO_COLOR", None)
        p = subprocess.Popen(
            [LAUNCH, "--no-build", "--check-only"],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            cwd=ROOT,
            env=env,
        )
        os.close(slave)
        chunks: list[bytes] = []
        while True:
            r, _, _ = select.select([master], [], [], 0.5)
            if r:
                try:
                    data = os.read(master, 65536)
                    if not data:
                        break
                    chunks.append(data)
                except OSError:
                    break
            elif p.poll() is not None:
                break
        os.close(master)
        rc = p.wait(timeout=10)
        raw = b"".join(chunks).decode("utf-8", "replace")
        assert rc == 0, f"PTY {cols} cols failed with {rc}"
        max_w = max(len(ANSI_RE.sub("", ln)) for ln in raw.replace("\r", "\n").splitlines())
        assert max_w <= cols, f"PTY {cols} cols overflowed: max_w={max_w}"
        assert raw.count("\x1b[?25l") == 1 and raw.count("\x1b[?25h") >= 1


def test_busy_port_fails_fast() -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    busy_port = srv.getsockname()[1]
    try:
        for extra_args in (["--no-build", "--no-browser", "--port", str(busy_port)],
                           ["--serve", "--no-build", "--port", str(busy_port)]):
            t0 = time.monotonic()
            rc, out = run_cmd(extra_args, timeout=10)
            dt = time.monotonic() - t0
            assert rc != 0, f"expected failure for busy port {busy_port} ({extra_args})"
            assert "already in use" in out, f"missing busy-port error message:\n{out}"
            assert dt < 5.0, f"busy-port check took too long ({dt:.1f}s)"
    finally:
        srv.close()


def test_hosts_relative_cwd_and_clean_shutdown() -> None:
    with tempfile.TemporaryDirectory(prefix="launch_e2e_py_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        for host, probe_host in (("0.0.0.0", "127.0.0.1"), ("::1", "[::1]"), ("::", "[::1]")):
            port = free_port()
            rel_data = f"data_{host.replace(':', '_')}"
            env = os.environ.copy()
            env["NO_COLOR"] = "1"
            env["INFERNIX_DEFAULT_MODEL"] = "none"
            p = subprocess.Popen(
                [LAUNCH, "--no-build", "--no-browser", "--host", host, "--port", str(port),
                 "--data-dir", rel_data, "--", "--no-autoload"],
                cwd=tmp,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )
            try:
                url = f"http://{probe_host}:{port}/launcher/api/session"
                ready = False
                for _ in range(60):
                    if p.poll() is not None:
                        break
                    try:
                        with urllib.request.urlopen(url, timeout=0.5) as r:
                            if r.status == 200:
                                ready = True
                                break
                    except Exception:
                        time.sleep(0.15)
                assert ready, f"launcher on host={host} did not become ready"
                p.send_signal(signal.SIGINT)
                out, _ = p.communicate(timeout=10)
                assert p.returncode == 0, f"non-zero exit {p.returncode} for host={host}:\n{out}"
                assert (tmp / rel_data / "infernix-launcher.json").is_file(), (
                    f"relative --data-dir was not resolved against caller cwd {tmp}"
                )
                assert not (tmp / rel_data / "infernix-launcher.lock").exists(), (
                    f"stale lockfile left behind for host={host}"
                )
                if ":" in host:
                    assert f"http://[{host}]:{port}" in out, f"missing bracketed IPv6 URL in:\n{out}"
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()


def test_missing_serve_model_fails_fast() -> None:
    rc, out = run_cmd(["--serve", "/nonexistent/missing.infernix", "--no-build", "--port", str(free_port())])
    assert rc != 0
    assert "not found" in out.lower()


def test_launch_tuning_profile_formats() -> None:
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    import launch_tuning

    prev = os.environ.get("INFERNIX_TUNING_PROFILE")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            td = pathlib.Path(tmp)
            # 1. "none" must disable loading even if home has a file.
            os.environ["INFERNIX_TUNING_PROFILE"] = "none"
            assert launch_tuning._resolve_profile_path() is None
            cfg_none = launch_tuning.load_scripts_tuning()
            assert cfg_none.tui_max_box_width == 96

            # 2. JSON profile loads overrides.
            jp = td / "tuning.json"
            jp.write_text('{"config":{"scripts":{"tui_max_box_width":72,"probe_timeout_secs":19}}}', encoding="utf-8")
            os.environ["INFERNIX_TUNING_PROFILE"] = str(jp)
            cfg_json = launch_tuning.load_scripts_tuning()
            assert cfg_json.tui_max_box_width == 72
            assert cfg_json.probe_timeout_secs == 19

            # 3. TOML profile loads overrides via tomllib.
            tp = td / "tuning.toml"
            tp.write_text("[config.scripts]\ntui_max_box_width = 84\nprobe_timeout_secs = 27\n", encoding="utf-8")
            os.environ["INFERNIX_TUNING_PROFILE"] = str(tp)
            cfg_toml = launch_tuning.load_scripts_tuning()
            assert cfg_toml.tui_max_box_width == 84
            assert cfg_toml.probe_timeout_secs == 27
    finally:
        if prev is None:
            os.environ.pop("INFERNIX_TUNING_PROFILE", None)
        else:
            os.environ["INFERNIX_TUNING_PROFILE"] = prev


def main() -> int:
    tests = [
        ("help", test_help),
        ("check_only_cached_and_no_spark_leak", test_check_only_cached_and_no_spark_leak),
        ("pty_narrow_and_wide", test_pty_narrow_and_wide),
        ("busy_port_fails_fast", test_busy_port_fails_fast),
        ("hosts_relative_cwd_and_clean_shutdown", test_hosts_relative_cwd_and_clean_shutdown),
        ("missing_serve_model_fails_fast", test_missing_serve_model_fails_fast),
        ("launch_tuning_profile_formats", test_launch_tuning_profile_formats),
    ]
    for name, fn in tests:
        t0 = time.monotonic()
        fn()
        print(f"[PASS] {name} ({time.monotonic() - t0:.2f}s)")
    print(f"All {len(tests)} launch.sh E2E scenarios passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
