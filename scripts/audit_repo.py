#!/usr/bin/env python3
"""Automated repository audit gate for Infernix native Rust reimplementation."""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

SOURCE_EXTS = {
    ".rs",
    ".cu",
    ".cuh",
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".mjs",
    ".sh",
}

EXCLUDED_DIRS = {".git", "target", "node_modules", "dist", "models"}

FORBIDDEN_FILENAMES = {
    "utils.rs",
    "helpers.rs",
    "common.rs",
    "misc.rs",
    "everything.rs",
}

MAX_LINES = 500
WARN_LINES = 400

# Strictly acyclic tier hierarchy matching docs/RUST_ARCHITECTURE.md.
CRATE_TIERS: dict[str, int] = {
    "infernix-core": 0,
    "infernix-artifact": 1,
    "infernix-text": 1,
    "infernix-media": 1,
    "infernix-ops": 1,
    "infernix-models": 2,
    "infernix-runtime": 3,
    "infernix-product": 4,
    "infernix-serving": 5,
    "infernix-launcher-core": 5,
    "infernix-autotune": 6,
    "infernix": 7,
    "infernix-serve": 7,
    "infernix-launcher": 7,
    "infernix-perplexity": 7,
    "infernix-certify": 7,
    "infernix-tools": 7,
}


def iter_source_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS)
        base = pathlib.Path(dirpath)
        for fname in sorted(filenames):
            p = base / fname
            if p.suffix in SOURCE_EXTS:
                files.append(p)
    return sorted(files)


def check_files() -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    placeholder_re = re.compile(r"\b(todo|unimplemented)\s*!\s*\(")

    for path in iter_source_files():
        rel = path.relative_to(ROOT).as_posix()
        if path.name in FORBIDDEN_FILENAMES:
            errors.append(f"forbidden catch-all filename: {rel}")

        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        count = len(lines)
        if count > MAX_LINES:
            errors.append(f"file exceeds {MAX_LINES} lines ({count}): {rel}")
        elif count > WARN_LINES:
            warnings.append(f"file approaches limit ({count}/{MAX_LINES}): {rel}")

        if path.suffix == ".rs":
            for lineno, line in enumerate(lines, start=1):
                stripped = line.lstrip()
                if stripped.startswith("//"):
                    continue
                if placeholder_re.search(line):
                    errors.append(f"prohibited placeholder macro in {rel}:{lineno}")

    return errors, warnings


def check_crate_dag() -> list[str]:
    errors: list[str] = []
    dep_re = re.compile(r"^\s*(infernix-[a-z0-9-]+)\s*=")
    for cargo_toml in sorted(ROOT.glob("crates/*/Cargo.toml")) + sorted(
        ROOT.glob("apps/*/Cargo.toml")
    ):
        crate_name = cargo_toml.parent.name
        if crate_name not in CRATE_TIERS:
            errors.append(f"unregistered crate tier for {crate_name}")
            continue
        tier = CRATE_TIERS[crate_name]
        in_deps = False
        for line in cargo_toml.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("["):
                in_deps = s in ("[dependencies]", "[dev-dependencies]", "[build-dependencies]")
                continue
            if not in_deps:
                continue
            m = dep_re.match(line)
            if not m:
                continue
            dep = m.group(1)
            if dep not in CRATE_TIERS:
                errors.append(f"{crate_name} depends on unknown internal crate {dep}")
                continue
            if CRATE_TIERS[dep] >= tier:
                errors.append(
                    f"DAG violation: {crate_name} (tier {tier}) depends on {dep} (tier {CRATE_TIERS[dep]})"
                )
    return errors


def run_cmd(cmd: list[str]) -> int:
    print(f"+ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT)
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="also run fmt, clippy, and cargo test")
    args = parser.parse_args()

    errors, warnings = check_files()
    errors.extend(check_crate_dag())

    for w in warnings:
        print(f"WARN: {w}")
    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)
    if errors:
        return 1

    print("Static audit checks passed (<=500 lines, DAG, filenames, placeholders).")
    if not args.full:
        return 0

    for cmd in (
        ["cargo", "fmt", "--all", "--", "--check"],
        ["cargo", "clippy", "--workspace", "--all-targets", "--", "-D", "warnings"],
        ["cargo", "test", "--workspace"],
    ):
        rc = run_cmd(cmd)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
