"""Render daily posterior share summaries and the polls used by the test filter."""

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from imageio_ffmpeg import get_ffmpeg_exe
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


@dataclass(frozen=True)
class SupportDay:
    date: str
    mean_pct: Sequence[float]   # D, R, O in percentage points on a 0–100 axis
    sd_pp: Sequence[float]
    polls_dr: Sequence[tuple[float, float]]  # Reported D, R as fractions


PARTIES = (("DEM", "Democratic", "#75BFFF"),
           ("REP", "Republican", "#FF8E80"),
           ("NEU", "Other / undecided", "#EAC76F"))
BACKGROUND, INK, MUTED, GRID = "#101B26", "#F4F7F6", "#AABBC6", "#344653"
FRAMES_PER_DAY = 3


@contextmanager
def _video_stream(path: Path, size: tuple[int, int], fps: int):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        movie = Path(tmp) / "support.mp4"
        # A seekable temporary file allows fast-start MP4 and atomic publication.
        args = [get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{size[0]}x{size[1]}",
                "-r", str(fps), "-i", "pipe:0", "-an",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(movie)]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin as frames:
                yield frames
            if encoder.wait():
                raise RuntimeError(f"FFmpeg failed to encode {path}.")
        movie.replace(path)


def write_support_video(path: Path, year: int, days: Sequence[SupportDay],
                        days_per_second: int, *, demo: bool = False) -> None:
    """One date at a time. Only the poll rings animate within a date."""
    if not days or type(days_per_second) is not int or days_per_second < 1:
        raise ValueError("A video needs at least one day and a positive integer playback rate.")

    fig = Figure(figsize=(12.8, 7.2), dpi=100, facecolor=BACKGROUND)
    canvas = FigureCanvasAgg(fig)
    left, right = .080, .944

    def label(x, y, value, size, *, color=INK, **kwargs):
        return fig.text(x, y, value, fontsize=size, color=color, va="center",
                        fontfamily="DejaVu Sans", **kwargs)

    def rule(y, *, color=GRID, width=1.0, **kwargs):
        line = Line2D([left, right], [y, y], transform=fig.transFigure,
                      color=color, linewidth=width, solid_capstyle="round", **kwargs)
        fig.add_artist(line)
        return line

    label(left, .927, "National electoral support", 26, weight="bold")
    subtitle = f"{year} U.S. presidential election"
    label(left, .870, subtitle + ("   /   Poll-only demo" if demo else ""), 12, color=MUTED)
    day_label = label(right, .914, "", 22, ha="right", animated=True)
    rule(.828)

    ax = fig.add_axes([left, .244, right - left, .325], facecolor=BACKGROUND)
    ax.set(xlim=(0, 100), ylim=(-.27, 1.09))
    ticks = np.arange(0, 101, 10)
    ax.set_xticks(ticks, [f"{value}%" for value in ticks])
    ax.set_yticks([0, .5, 1], ["0", "0.5", "1"])
    ax.tick_params(length=0, colors=MUTED, labelsize=10, pad=7)
    ax.spines[:].set_visible(False)
    ax.grid(color=GRID, linewidth=.7, alpha=.72)
    ax.axhline(0, color=MUTED, linewidth=.9, alpha=.8)
    label(left, .606, "Relative density  ·  peak = 1", 11, color=MUTED)
    poll_label = label(right, .606, "", 12, ha="right", animated=True)
    label(left, .159, "Rings mark reported poll shares", 11, color=MUTED)
    label(right, .159, "Support share (%)", 11, color=MUTED, ha="right")
    rule(.101, width=2.2)
    elapsed = rule(.101, color=INK, width=2.2, marker="o", markersize=4,
                   markevery=[-1], animated=True)
    label(left, .056, days[0].date, 10, color=MUTED)
    label(right, .056, days[-1].date, 10, color=MUTED, ha="right")

    # Sampling in standard deviations keeps very narrow peaks sharp at any x position.
    z = np.linspace(-5.5, 5.5, 241)
    bell = np.exp(-.5 * z**2)
    numbers, spreads, fills, curves = [], [], [], []
    for i, (short, name, color) in enumerate(PARTIES):
        x = left + i * .307
        label(x, .765, f"{short}   /   {name}", 12, color=color, weight="bold")
        numbers.append(label(x, .688, "", 26, weight="bold", animated=True))
        spreads.append(label(x + .140, .686, "", 12, color=MUTED, animated=True))
        fills.append(ax.fill_between(z, 0, bell, color=color, alpha=.20,
                                     linewidth=0, animated=True))
        line, = ax.plot(z, bell, color=color, linewidth=2.6, animated=True)
        curves.append(line)

    rings = ax.scatter([], [], facecolors="none", linewidths=1.6, clip_on=False, animated=True)
    dots = ax.scatter([], [], s=12, linewidths=0, clip_on=False, animated=True)
    canvas.draw()
    background = canvas.copy_from_bbox(fig.bbox)
    daily_artists = [*fills, *curves, *numbers, *spreads, day_label, poll_label, elapsed]
    colors = [party[2] for party in PARTIES]

    with _video_stream(path, canvas.get_width_height(), FRAMES_PER_DAY * days_per_second) as frames:
        for index, day in enumerate(days):
            day_label.set_text(date.fromisoformat(day.date).strftime("%b %d, %Y"))
            count = len(day.polls_dr)
            poll_label.set_text(f"{count} poll{'s' if count != 1 else ''} today")
            poll_label.set_color(INK if count else MUTED)
            fraction = index / max(1, len(days) - 1)
            elapsed.set_xdata([left, left + (right - left) * fraction])
            for mean, sd, fill, curve, number, spread in zip(
                day.mean_pct, day.sd_pp, fills, curves, numbers, spreads, strict=True
            ):
                xs = mean + sd * z
                fill.set_data(xs, 0, bell)
                curve.set_xdata(xs)
                number.set_text(f"{mean:.1f}%")
                spread.set_text(f"SD  {sd:.1f} pp")

            canvas.restore_region(background)
            for artist in daily_artists:
                fig.draw_artist(artist)

            if count:
                dr = np.asarray(day.polls_dr) * 100
                shares = np.column_stack((dr, np.maximum(0, 100 - dr.sum(axis=1))))
                # Separate same-day polls vertically; keep their reported x values exact.
                lanes = np.linspace(-.07, -.22, count) if count > 1 else [-.14]
                points = np.column_stack((shares.ravel(), np.repeat(lanes, 3)))
                rings.set_offsets(points)
                dots.set_offsets(points)
                rings.set_edgecolors(colors * count)
                dots.set_facecolors(colors * count)
                chart = canvas.copy_from_bbox(fig.bbox)
            for step in range(FRAMES_PER_DAY):
                if count:
                    canvas.restore_region(chart)
                    rings.set_sizes([40 + 65 * step])
                    rings.set_alpha(1 - .33 * step)
                    fig.draw_artist(rings)
                    fig.draw_artist(dots)
                frames.write(canvas.buffer_rgba())


def write_trend_video(path: Path, year: int, days: Sequence[SupportDay], days_per_second: int) -> None:
    """Reveal observed polls and filtered means through today, with current posterior SD whiskers."""
    if not days or type(days_per_second) is not int or days_per_second < 1:
        raise ValueError("A video needs at least one day and a positive integer playback rate.")

    dates = [date.fromisoformat(day.date) for day in days]
    remaining = np.array([(dates[-1] - day).days for day in dates])
    use_weeks = remaining[0] >= 28
    x = remaining / 7 if use_weeks else remaining
    pad = max(float(x[0]), 1) * .015
    means = np.asarray([day.mean_pct for day in days])

    fig = Figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    left, right = .085, .946
    ink, muted = "#182C3D", "#526674"
    fig.text(left, .913, "National support trend", fontsize=25, weight="bold", color=ink)
    fig.text(left, .865, f"{year} U.S. presidential election", fontsize=13, color=muted)
    stamp = fig.text(right, .917, "", fontsize=18, ha="right", color=ink, animated=True)
    countdown = fig.text(right, .865, "", fontsize=12, ha="right", color=muted, animated=True)

    ax = fig.add_axes([left, .174, right - left, .536])
    ax.set_xlim(x[0] + pad, -pad)
    ticks = MaxNLocator(nbins=8, integer=True).tick_values(0, max(x[0], 1))
    ax.set_xticks(ticks[(ticks >= 0) & (ticks <= x[0])])
    ceiling = 60
    ax.set_yticks(range(0, 101, 10))
    ax.set_ylim(-1, ceiling + 1)
    ax.set_ylabel("Support (%)", fontsize=12, color=ink)
    ax.set_xlabel("Weeks to election day" if use_weeks else "Days to election day", fontsize=12, color=ink)
    ax.tick_params(labelsize=10, colors=muted, length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#DDE4E9", linewidth=.8)
    fig.text(left, .035, "Dots show individual polls. Lines trace daily estimates. Whiskers show today's mean ± 1 SD.",
             fontsize=11, color=muted)

    cursor = ax.axvline(x[0], color="#8C9CA6", linestyle=":", linewidth=1, animated=True)
    poll_artists, lines, whiskers, markers, readouts = [], [], [], [], []
    # Darker variants of the density video's party colors for the white background.
    for i, ((_, name, _), color) in enumerate(zip(PARTIES, ("#2169A7", "#BE4744", "#996708"), strict=True)):
        column = left + i * .30
        fig.text(column, .795, name, fontsize=12, weight="bold", color=color)
        readouts.append(fig.text(column, .75, "", fontsize=16, color=ink, animated=True))
        poll_artists.append(ax.scatter([], [], color=color, s=19, alpha=.32, linewidths=0, animated=True))
        line, = ax.plot([], [], color=color, linewidth=2, animated=True)
        bar, = ax.plot([], [], color=color, linewidth=2, marker="_", markersize=10,
                       markeredgewidth=1.8, animated=True)
        point, = ax.plot([], [], color=color, marker="o", markersize=5, markeredgecolor="white",
                         markeredgewidth=.7, linestyle="none", animated=True)
        lines.append(line)
        whiskers.append(bar)
        markers.append(point)

    canvas.draw()
    background = canvas.copy_from_bbox(fig.bbox)
    artists = [cursor, *poll_artists, *lines, *whiskers, *markers, *readouts, stamp, countdown]
    poll_points = [[] for _ in PARTIES]
    with _video_stream(path, canvas.get_width_height(), days_per_second) as frames:
        for i, day in enumerate(days):
            today = x[i]
            cursor.set_xdata([today, today])
            stamp.set_text(dates[i].strftime("%b %d, %Y"))
            n = remaining[i]
            countdown.set_text(f"{n} day{'s' if n != 1 else ''} to election" if n else "Election day")
            highest = max(np.add(day.mean_pct, day.sd_pp))
            for dem, rep in day.polls_dr:
                for points, share in zip(poll_points, (dem, rep, max(0., 1 - dem - rep)), strict=True):
                    value = 100 * share
                    highest = max(highest, value)
                    points.append((today, value))
            for j, (mean, sd) in enumerate(zip(day.mean_pct, day.sd_pp, strict=True)):
                if day.polls_dr:
                    poll_artists[j].set_offsets(poll_points[j])
                lines[j].set_data(x[:i + 1], means[:i + 1, j])
                whiskers[j].set_data([today, today], np.clip([mean - sd, mean + sd], 0, 100))
                markers[j].set_data([today], [mean])
                readouts[j].set_text(f"{mean:.1f}%  ± {sd:.1f} pp")

            # Expand only when a value visible as of today exceeds the current range.
            if ceiling < 100 and highest > ceiling:
                ceiling = min(100, 10 * np.ceil(highest / 10))
                ax.set_ylim(-1, ceiling + 1)
                canvas.draw()
                background = canvas.copy_from_bbox(fig.bbox)
            canvas.restore_region(background)
            for artist in artists:
                fig.draw_artist(artist)
            frames.write(canvas.buffer_rgba())
