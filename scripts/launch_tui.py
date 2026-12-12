"""24-bit truecolor terminal UI and intricate real-progress renderer for launch.sh."""

from __future__ import annotations

from dataclasses import dataclass, field
import atexit
import os
import re
import shutil
import sys

from launch_tuning import SCRIPTS_TUNING

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
BLOCKS = (" ", "▏", "▎", "▍", "▌", "▋", "▊", "▉", "█")
SPARKS = ("▁", "▂", "▃", "▄", "▅", "▆", "▇", "█")
SPINNERS = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
BOX_W = SCRIPTS_TUNING.tui_max_box_width

PAL_CYBER = ((56, 189, 248), (129, 140, 248), (236, 72, 153))
PAL_EMERALD = ((16, 185, 129), (45, 212, 191), (56, 189, 248))
PAL_AMBER = ((251, 191, 36), (249, 115, 22), (244, 63, 94))
PAL_THERMAL = ((34, 197, 94), (250, 204, 21), (249, 115, 22), (239, 68, 68))

BORDER_RGB = (78, 92, 124)
MUTED_RGB = (132, 145, 174)
TRACK_RGB = (52, 60, 82)
TEXT_RGB = (229, 236, 248)
OK_RGB = (52, 211, 153)
WARN_RGB = (251, 191, 36)
ERR_RGB = (248, 113, 113)
ACCENT_RGB = (56, 189, 248)


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def visible_len(text: str) -> int:
    return len(strip_ansi(text))


def pad_vis(text: str, width: int) -> str:
    extra = width - visible_len(text)
    return f"{text}{' ' * extra}" if extra > 0 else text


def trunc_vis(text: str, width: int) -> str:
    if visible_len(text) <= width:
        return text
    plain = strip_ansi(text)
    if width <= 3:
        return plain[:width]
    return plain[: width - 1] + "…"


class Style:
    def __init__(self, color: bool | None = None) -> None:
        if color is None:
            no_color = bool(os.environ.get("NO_COLOR", ""))
            self.color = sys.stdout.isatty() and not no_color
        else:
            self.color = color

    def fg(self, rgb: tuple[int, int, int], text: str, bold: bool = False) -> str:
        if not self.color:
            return text
        b = "1;" if bold else ""
        return f"\x1b[{b}38;2;{rgb[0]};{rgb[1]};{rgb[2]}m{text}\x1b[0m"

    def gradient(
        self,
        text: str,
        stops: tuple[tuple[int, int, int], ...],
        bold: bool = False,
    ) -> str:
        if not self.color or not text:
            return text
        n = max(1, len(text) - 1)
        out: list[str] = []
        b = "1;" if bold else ""
        for idx, ch in enumerate(text):
            r, g, bl = sample_palette(stops, idx / n)
            out.append(f"\x1b[{b}38;2;{r};{g};{bl}m{ch}")
        out.append("\x1b[0m")
        return "".join(out)


def lerp_rgb(
    a: tuple[int, int, int], b: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
        int(a[2] + (b[2] - a[2]) * t),
    )


def sample_palette(
    stops: tuple[tuple[int, int, int], ...], t: float
) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    if len(stops) == 1:
        return stops[0]
    scaled = t * (len(stops) - 1)
    idx = min(len(stops) - 2, int(scaled))
    return lerp_rgb(stops[idx], stops[idx + 1], scaled - idx)


def render_gradient_bar(
    st: Style,
    fraction: float,
    width: int,
    palette: tuple[tuple[int, int, int], ...] = PAL_CYBER,
    phase: float = 0.0,
    shimmer: bool = True,
) -> str:
    frac = max(0.0, min(1.0, fraction))
    eighths = int(round(frac * width * 8))
    full_cells = eighths // 8
    rem = eighths % 8
    cells: list[str] = []
    for i in range(width):
        pos = i / max(1, width - 1)
        if i < full_cells:
            rgb = sample_palette(palette, pos)
            if shimmer and frac < 0.999:
                dist = abs(((pos - (phase % 1.0) + 1.5) % 1.0) - 0.5)
                boost = max(0.0, 1.0 - dist * 9.0) * 0.45
                rgb = lerp_rgb(rgb, (255, 255, 255), boost)
            cells.append(st.fg(rgb, "█") if st.color else "#")
        elif i == full_cells and rem > 0:
            rgb = lerp_rgb(sample_palette(palette, pos), (255, 255, 255), 0.28)
            cells.append(st.fg(rgb, BLOCKS[rem]) if st.color else ":")
        else:
            ch = "┄" if st.color else "-"
            cells.append(st.fg(TRACK_RGB, ch))
    return "".join(cells)


def render_gauge_bar(st: Style, used: float, total: float, width: int) -> str:
    frac = (used / total) if total > 0 else 0.0
    frac = max(0.0, min(1.0, frac))
    eighths = int(round(frac * width * 8))
    full_cells = eighths // 8
    rem = eighths % 8
    rgb_full = sample_palette(PAL_THERMAL, frac)
    ticks = {width // 4, width // 2, (3 * width) // 4}
    cells: list[str] = []
    for i in range(width):
        if i < full_cells:
            rgb = lerp_rgb(PAL_THERMAL[0], rgb_full, i / max(1, full_cells))
            cells.append(st.fg(rgb, "█") if st.color else "#")
        elif i == full_cells and rem > 0:
            cells.append(st.fg(rgb_full, BLOCKS[rem]) if st.color else ":")
        else:
            ch = "┆" if i in ticks else "░"
            cells.append(st.fg(TRACK_RGB, ch) if st.color else ".")
    return "".join(cells)


def render_sparkline(st: Style, samples: list[float], width: int) -> str:
    if not samples:
        return st.fg(TRACK_RGB, "─" * width)
    tail = samples[-width:]
    hi = max(max(tail), 1e-6)
    pad = " " * max(0, width - len(tail))
    chars: list[str] = [pad] if pad else []
    for val in tail:
        ratio = max(0.0, min(1.0, val / hi))
        glyph = SPARKS[min(7, int(round(ratio * 7)))]
        chars.append(st.fg(sample_palette(PAL_EMERALD, ratio), glyph))
    return "".join(chars)


@dataclass
class StageState:
    key: str
    label: str
    status: str = "pending"  # pending | active | cached | done | failed
    frac: float = 0.0
    elapsed: float = 0.0
    detail: str = ""


@dataclass
class Telemetry:
    rustc: str = "probing..."
    cargo: str = "probing..."
    nvcc: str = "probing..."
    gpu_name: str = "probing..."
    driver: str = "-"
    vram_used_mib: float = 0.0
    vram_total_mib: float = 0.0
    gpu_util: float = 0.0
    gpu_temp: float = 0.0
    power_w: float = 0.0
    power_lim_w: float = 0.0
    ram_used_gib: float = 0.0
    ram_total_gib: float = 0.0
    cpu_cores: int = 0
    disk_used_gib: float = 0.0
    disk_total_gib: float = 0.0


@dataclass
class DashModel:
    version: str
    mode_label: str
    profile: str
    stages: list[StageState] = field(default_factory=list)
    hw: Telemetry = field(default_factory=Telemetry)
    active_title: str = "Initializing"
    active_detail: str = ""
    active_frac: float = 0.0
    spark_samples: list[float] = field(default_factory=list)
    spark_label: str = ""
    bins: list[tuple[str, str, float]] = field(default_factory=list)
    ready_info: dict[str, str] | None = None
    tick: int = 0


def target_box_width(st: Style) -> int:
    if not st.color:
        return BOX_W
    cols = shutil.get_terminal_size((BOX_W, 24)).columns
    return max(56, min(BOX_W, cols))


def frame_box(st: Style, title: str, rows: list[str], inner_w: int = BOX_W - 2) -> list[str]:
    if title:
        fill = max(0, inner_w - visible_len(title) - 3)
        head = (
            st.fg(BORDER_RGB, "╭─ ")
            + st.fg(ACCENT_RGB, title, bold=True)
            + st.fg(BORDER_RGB, f" {'─' * fill}╮")
        )
    else:
        head = st.fg(BORDER_RGB, f"╭{'─' * inner_w}╮")
    out = [head]
    left = st.fg(BORDER_RGB, "│ ")
    right = st.fg(BORDER_RGB, " │")
    content_w = inner_w - 2
    for row in rows:
        trimmed = trunc_vis(row, content_w)
        out.append(f"{left}{pad_vis(trimmed, content_w)}{right}")
    out.append(st.fg(BORDER_RGB, f"╰{'─' * inner_w}╯"))
    return out


def render_pipeline_row(
    st: Style, stages: list[StageState], tick: int, box_w: int = BOX_W
) -> list[str]:
    pills: list[str] = []
    for idx, s in enumerate(stages):
        if s.status == "done":
            icon = st.fg(OK_RGB, "✓")
            lbl = st.fg(TEXT_RGB, s.label, bold=True)
            tm = st.fg(MUTED_RGB, f"{s.elapsed:.1f}s")
        elif s.status == "cached":
            icon = st.fg(ACCENT_RGB, "★")
            lbl = st.fg(ACCENT_RGB, s.label, bold=True)
            tm = st.fg(MUTED_RGB, "cached")
        elif s.status == "active":
            sp = SPINNERS[tick % len(SPINNERS)]
            icon = st.fg(WARN_RGB, sp)
            lbl = st.gradient(s.label, PAL_CYBER, bold=True)
            tm = st.fg(WARN_RGB, f"{int(s.frac * 100):2d}%")
        elif s.status == "failed":
            icon = st.fg(ERR_RGB, "✗")
            lbl = st.fg(ERR_RGB, s.label, bold=True)
            tm = st.fg(ERR_RGB, "fail")
        else:
            icon = st.fg(TRACK_RGB, "○")
            lbl = st.fg(MUTED_RGB, s.label)
            tm = st.fg(TRACK_RGB, "--")
        pills.append(f"{icon} {lbl} {tm}")
        if idx + 1 < len(stages):
            pills.append(st.fg(BORDER_RGB, "▸"))
    done_weight = sum(
        1.0 if s.status in ("done", "cached") else (s.frac if s.status == "active" else 0.0)
        for s in stages
    )
    overall = done_weight / max(1, len(stages))
    bar = render_gradient_bar(st, overall, max(12, box_w - 22), PAL_CYBER, phase=tick * 0.06)
    line1 = " ".join(pills)
    line2 = f"{st.fg(MUTED_RGB, 'OVERALL')}  {bar}  {st.fg(TEXT_RGB, f'{overall * 100:5.1f}%', bold=True)}"
    return [line1, line2]


def render_dashboard(st: Style, m: DashModel, box_w: int = BOX_W) -> list[str]:
    inner_w = box_w - 2
    content_w = box_w - 4
    banner = [
        st.gradient("█▀▄ █▀█ █▀▀ ▄▀█ █▀▄ █▄ █ █▀█ █ █ █▀▀ █ █ ▀█▀", PAL_CYBER, bold=True),
        st.gradient("█▄▀ █▀▄ ██▄ █▀█ █▄▀ █ ▀█ █▄█ ▀▄█ █▄█ █▀█  █ ", PAL_EMERALD, bold=True)
        + "  "
        + st.fg(MUTED_RGB, f"Infernix Rust v{m.version} · {m.mode_label} · {m.profile}"),
    ]
    lines = frame_box(st, "", banner, inner_w=inner_w)

    hw = m.hw
    vram_g = render_gauge_bar(st, hw.vram_used_mib, hw.vram_total_mib, 16)
    ram_g = render_gauge_bar(st, hw.ram_used_gib, hw.ram_total_gib, 14)
    disk_g = render_gauge_bar(st, hw.disk_used_gib, hw.disk_total_gib, 14)
    vram_txt = (
        f"{hw.vram_used_mib / 1024:.1f}/{hw.vram_total_mib / 1024:.1f} GiB"
        if hw.vram_total_mib > 0
        else "n/a"
    )
    gpu_stats = (
        f"{hw.gpu_util:3.0f}% util · {hw.gpu_temp:2.0f}°C · {hw.power_w:3.0f}/{hw.power_lim_w:3.0f}W"
        if hw.vram_total_mib > 0
        else "no GPU telemetry"
    )
    hw_rows = [
        f"{st.fg(MUTED_RGB, 'Toolchain')}  {st.fg(TEXT_RGB, hw.rustc)}  {st.fg(BORDER_RGB, '|')}  {st.fg(TEXT_RGB, hw.nvcc)}",
        f"{st.fg(MUTED_RGB, 'GPU      ')}  {st.fg(ACCENT_RGB, hw.gpu_name, bold=True)} {st.fg(MUTED_RGB, f'(drv {hw.driver})')}",
        f"{st.fg(MUTED_RGB, 'VRAM     ')}  {vram_g} {st.fg(TEXT_RGB, vram_txt)}  {st.fg(MUTED_RGB, gpu_stats)}",
        f"{st.fg(MUTED_RGB, 'Host RAM ')}  {ram_g} {st.fg(TEXT_RGB, f'{hw.ram_used_gib:.1f}/{hw.ram_total_gib:.1f}G')}  {st.fg(MUTED_RGB, f'{hw.cpu_cores}t')}  Disk {disk_g} {st.fg(TEXT_RGB, f'{hw.disk_used_gib:.0f}/{hw.disk_total_gib:.0f}G')}",
    ]
    lines.extend(frame_box(st, "SYSTEM & CUDA", hw_rows, inner_w=inner_w))

    sub_w = max(10, content_w - len(m.active_title) - 12)
    sub_bar = render_gradient_bar(st, m.active_frac, sub_w, PAL_EMERALD, phase=m.tick * 0.08)
    pipe_rows = render_pipeline_row(st, m.stages, m.tick, box_w=box_w)
    sp = SPINNERS[m.tick % len(SPINNERS)] if m.active_frac < 1.0 else "✔"
    pipe_rows.append(
        f"{st.fg(ACCENT_RGB, sp)} {st.fg(TEXT_RGB, m.active_title, bold=True)}  {sub_bar} {st.fg(TEXT_RGB, f'{m.active_frac * 100:5.1f}%')}"
    )
    detail_line = st.fg(MUTED_RGB, m.active_detail or "standing by")
    if m.spark_samples:
        spark_w = min(22, max(8, content_w - 40))
        spark = render_sparkline(st, m.spark_samples, spark_w)
        detail_w = max(16, content_w - spark_w - len(m.spark_label) - 4)
        detail_line = f"{trunc_vis(detail_line, detail_w)}  {st.fg(MUTED_RGB, m.spark_label)} {spark}"
    pipe_rows.append(detail_line)
    if m.bins:
        row_a = "  ".join(render_bin_pill(st, b) for b in m.bins[:3])
        row_b = "  ".join(render_bin_pill(st, b) for b in m.bins[3:])
        pipe_rows.extend([row_a, row_b])
    lines.extend(frame_box(st, "PIPELINE", pipe_rows, inner_w=inner_w))

    if m.ready_info:
        r = m.ready_info
        meta = f"(PID {r['pid']}, ready in {r['elapsed']})"
        ready_rows = [
            f"{st.fg(OK_RGB, '● READY', bold=True)}  {st.gradient(r['url'], PAL_CYBER, bold=True)}  {st.fg(MUTED_RGB, meta)}",
            f"{st.fg(MUTED_RGB, 'Target ')}  {st.fg(TEXT_RGB, r['target'])}",
            f"{st.fg(MUTED_RGB, 'Routes ')}  {st.fg(TEXT_RGB, r['routes'])}",
            st.fg(MUTED_RGB, "Streaming live server output below — press Ctrl+C to shut down cleanly."),
        ]
        lines.extend(frame_box(st, "LIVE ENDPOINT", ready_rows, inner_w=inner_w))
    return lines


def render_bin_pill(st: Style, item: tuple[str, str, float]) -> str:
    name, state, mib = item
    short = name.replace("infernix-", "")
    if state == "ok":
        return f"{st.fg(OK_RGB, '✓')} {st.fg(TEXT_RGB, f'{short:<10}')} {st.fg(MUTED_RGB, f'{mib:5.1f}M')}"
    if state == "fail":
        return f"{st.fg(ERR_RGB, '✗')} {st.fg(ERR_RGB, f'{short:<10}')} {st.fg(ERR_RGB, '  fail')}"
    if state == "run":
        return f"{st.fg(WARN_RGB, '▸')} {st.fg(WARN_RGB, f'{short:<10}')} {st.fg(MUTED_RGB, ' check')}"
    return f"{st.fg(TRACK_RGB, '·')} {st.fg(MUTED_RGB, f'{short:<10}')} {st.fg(TRACK_RGB, '   ...')}"


class LivePanel:
    def __init__(self, st: Style) -> None:
        self.st = st
        self._last_lines = 0
        self._hidden = False
        if self.st.color:
            sys.stdout.write("\x1b[?25l")
            sys.stdout.flush()
            self._hidden = True
            atexit.register(self.close)

    def draw(self, model: DashModel, force_log: bool = False) -> None:
        model.tick += 1
        frame = render_dashboard(self.st, model, box_w=target_box_width(self.st))
        if not self.st.color:
            if force_log:
                print("\n".join(frame), flush=True)
            else:
                print(
                    f"[{model.active_title}] {model.active_frac * 100:5.1f}% - {model.active_detail}",
                    flush=True,
                )
            return
        buf: list[str] = []
        if self._last_lines > 0:
            buf.append(f"\x1b[{self._last_lines}A\r")
        for ln in frame:
            buf.append(f"{ln}\x1b[K\n")
        if self._last_lines > len(frame):
            for _ in range(self._last_lines - len(frame)):
                buf.append("\x1b[K\n")
            buf.append(f"\x1b[{self._last_lines - len(frame)}A")
        sys.stdout.write("".join(buf))
        sys.stdout.flush()
        self._last_lines = len(frame)

    def close(self) -> None:
        if self._hidden:
            sys.stdout.write("\x1b[?25h")
            sys.stdout.flush()
            self._hidden = False
