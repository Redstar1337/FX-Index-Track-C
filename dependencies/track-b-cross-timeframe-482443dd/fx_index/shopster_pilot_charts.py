"""Static masked and scored charts for the paired quote pilot."""

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter
import numpy as np
from PIL import Image

from .shopster_pilot_ticks import UNIT, timestamp


def _style(axis):
    axis.set_facecolor("#111a28")
    axis.tick_params(colors="#c3d1e4", labelsize=8)
    axis.grid(color="#8dabc8", lw=.6, alpha=.17)
    axis.set_axisbelow(True)
    for edge in axis.spines.values():
        edge.set_color("#38475c")


def draw(path: Path, case_id: str, case, outcomes=None):
    tape, episode, mask = case.tape, case.episode, case.snapshot
    stop = mask.quote
    if outcomes:
        clocks = [index for row in outcomes for index in (row["decision_index"], row["quote_index"]) if index is not None]
        stop = max([stop, *clocks])
    right = int(np.searchsorted(tape.closes, stop, side="right"))
    left = max(0, min(episode.a_bar - 12, right - 78))
    if outcomes:
        right = min(len(tape.bars), right + 9)
    block = tape.bars[left:right]
    x = np.arange(left, right)
    fig = Figure(figsize=(11.8, 5.0 if outcomes else 3.38), dpi=142, facecolor="#0b111b", layout="constrained")
    FigureCanvasAgg(fig)
    if outcomes:
        chart, oscillator = fig.subplots(2, 1, sharex=True, height_ratios=(3, 1))
        _style(oscillator)
    else:
        chart = fig.subplots()
    _style(chart)
    opens, highs, lows, closes = np.array([tuple(getattr(bar, field) for field in ("open", "high", "low", "close"))
                                          for bar in block]).T / UNIT
    colors = np.where(closes >= opens, "#5cdbba", "#f18a8d")
    chart.add_collection(LineCollection([[(i, low), (i, high)] for i, low, high in zip(x, lows, highs, strict=True)],
                                        colors=colors, linewidths=.72))
    chart.bar(x, np.maximum(abs(closes - opens), .000004), width=.64, bottom=np.minimum(opens, closes),
              color=colors, zorder=3)
    def quote_x(index):
        return int(np.searchsorted(tape.closes, index, side="right")) - .36
    chart.set_xlim(left - 1, max(right + .65, quote_x(mask.quote) + 1.1))
    y_span = max(highs) - min(lows)
    c = int(tape.ticks[mask.c, 1]) / UNIT
    chart.set_ylim(min(min(lows), c) - .14*y_span, max(max(highs), c) + .19*y_span)
    chart.yaxis.set_major_formatter(FormatStrFormatter("%.5f"))
    for name, index, price in (("A", episode.a_bar, episode.a / UNIT),
                               ("B", episode.b_bar, episode.b / UNIT), ("C", quote_x(mask.c), c)):
        offset = 8 if (name == "B") == (episode.side == 1) else -12
        chart.scatter(index, price, color="#fbd48a", s=16, zorder=5)
        chart.annotate(name, (index, price), (0, offset), textcoords="offset points", color="#ffdf9f",
                       ha="center", va="center", weight="semibold", fontsize=9, zorder=6)
    chart.axvline(quote_x(mask.quote), color="#aebbd1", ls=":", lw=.85, label="Review cutoff")
    chart.scatter(quote_x(mask.quote), int(tape.ticks[mask.quote, 1]) / UNIT, marker="D", s=11,
                  color="#edf6ff", zorder=6)
    last = timestamp(tape.ticks[mask.quote, 0])
    heading = f"{case_id} · {tape.detector.pair[:3]}/{tape.detector.pair[3:]} · {'Long' if episode.side == 1 else 'Short'} · {last:%Y-%m-%d %H:%M:%S} UTC"
    fig.suptitle(heading, fontsize=12, color="#edf6ff", weight="semibold")
    if outcomes:
        macd = np.array(tape.macd[left:right]) * 10_000
        oscillator.bar(x, macd, width=.82, color=np.where(macd >= 0, "#bac5d3", "#ca78e6"))
        oscillator.plot(x, np.array(tape.signal[left:right]) * 10_000, color="#ff7b5d", lw=1.05)
        oscillator.set_ylabel("ZL MACD\n(pips)", color="#c3d1e4", size=8)
        for item, color, lift in zip(outcomes, ("#c6aff8", "#79bcff", "#5de1ab"), (8, 18, 28), strict=True):
            if item["decision_index"] is None:
                continue
            pos = quote_x(item["decision_index"])
            y = item["decision_price"]
            chart.scatter(pos, y, s=32, marker="D", color=color, zorder=7)
            chart.annotate(item["policy"].replace("_", " "), (pos, y), (5, lift), textcoords="offset points",
                           fontsize=7.5, color=color, weight="semibold",
                           arrowprops={"arrowstyle": "-", "color": color, "lw": .7})
            if item["quote_index"] is not None:
                chart.scatter(quote_x(item["quote_index"]), item["quote_price"], s=34,
                              marker="o" if item["status"] == "ELIGIBLE_QUOTE" else "x",
                              color=color, zorder=8)
        lo = min([min(lows), *[row["quote_price"] for row in outcomes if row["quote_price"] is not None]])
        hi = max([max(highs), *[row["quote_price"] for row in outcomes if row["quote_price"] is not None]])
        chart.set_ylim(min(chart.get_ylim()[0], lo - .07*y_span), max(chart.get_ylim()[1], hi + .13*y_span))
    axis = oscillator if outcomes else chart
    idx = np.linspace(left, right-1, 6, dtype=int)
    axis.set_xticks(idx, [timestamp(tape.ticks[tape.bars[i].quote, 0]).strftime("%H:%M:%S") for i in idx])
    with path.open("xb") as image:
        fig.savefig(image, format="png", facecolor=fig.get_facecolor())


def contact_sheets(directory: Path, cases: list[str]):
    for start in range(0, len(cases), 8):
        names = cases[start:start+8]
        width, height = 1160, 332
        sheet = Image.new("RGB", (width * 2, height * 4), "#0b111b")
        for i, name in enumerate(names):
            with Image.open(directory / f"{name}.png") as chart:
                sheet.paste(chart.convert("RGB").resize((width, height), Image.Resampling.LANCZOS),
                            ((i % 2) * width, (i // 2) * height))
        with (directory.parent / f"masked-{start//8+1}.png").open("xb") as output:
            sheet.save(output, format="PNG")
