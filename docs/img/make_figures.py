"""Generate the README figures (SVG, light and dark via prefers-color-scheme).

    python docs/img/make_figures.py

Numbers are copied from docs/CHORDNET.md (15-seed means); update both together.
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent

STYLE = """
<style>
  .bg { fill: #ffffff; }
  .t1 { fill: #191919; font: 600 15px system-ui, -apple-system, 'Segoe UI', sans-serif; }
  .t2 { fill: #191919; font: 400 13px system-ui, -apple-system, 'Segoe UI', sans-serif; }
  .t3 { fill: #666666; font: 400 12px system-ui, -apple-system, 'Segoe UI', sans-serif; }
  .h  { fill: #191919; font: 700 20px system-ui, -apple-system, 'Segoe UI', sans-serif; }
  .ch { fill: #666666; font: 700 11px system-ui, -apple-system, 'Segoe UI', sans-serif; letter-spacing: .12em; }
  .card { fill: #f6f7f9; stroke: #e3e5e8; }
  .rail { stroke: #d5d8dc; }
  .grid { stroke: #ececec; }
  .axis { stroke: #bdbdbd; }
  .s1 { stroke: #257de0; fill: #257de0; } .s2 { stroke: #f47230; fill: #f47230; }
  .pos { fill: #0aac23; } .neg { fill: #dc3c3d; } .neu { fill: #6a4ce2; } .todo { fill: #9e9e9e; }
  .ring { stroke: #ffffff; }
  @media (prefers-color-scheme: dark) {
    .bg { fill: #191919; }
    .t1, .t2, .h { fill: #efefef; } .t3, .ch { fill: #9c9c9c; }
    .card { fill: #222326; stroke: #34363a; } .rail { stroke: #3a3c40; }
    .grid { stroke: #2b2b2b; } .axis { stroke: #555555; }
    .s1 { stroke: #338ced; fill: #338ced; } .s2 { stroke: #e76624; fill: #e76624; }
    .neu { fill: #9887ef; } .ring { stroke: #191919; }
  }
</style>
"""

# (chapter, status, title, detail)   status: pos / neg / neu / todo
JOURNEY = [
    ("FOUNDATIONS", "pos", "Phase 2: the memory carries the key", "ChordNet learns delayed recall; probes read the key from memory m"),
    ("FOUNDATIONS", "neg", "Phase 3.x: GRU and Transformer win", "3-20x faster; coupling and resonance off (kappa = 0) changes nothing"),
    ("FOUNDATIONS", "neu", "Experiment B: associative recall", "recurrent models near-tied on 1-16 stored pairs"),
    ("WHAT HELPS THE OSCILLATORS", "pos", "Oscillators beat a GRU cell in the same pipeline", "+0.031 at 8 pairs, 15 seeds"),
    ("WHAT HELPS THE OSCILLATORS", "pos", "The mechanism: balanced per-mode drive", "omega^2 or calibrated scaling; constant drive is far worse"),
    ("WHAT HELPS THE OSCILLATORS", "pos", "One learned global gain is enough", "drive settles ~6.7x weaker; beats the GRU cell by +0.104 (8 pairs), +0.179 held-out"),
    ("SECOND TASK: TEMPORAL XOR", "pos", "Oscillators hold two bits through longer gaps", "gap 32: +0.250, 14/15 seeds; unequal gaps: +0.307, 15/15"),
    ("SECOND TASK: TEMPORAL XOR", "neu", "Hold time is not the limit, padding is", "96 distractors between the bits: 0.94; 96 before and after: 0.61"),
    ("WHY IT FAILS AT LENGTH", "neu", "Nothing is forgotten", "a linear probe reads both bits and the XOR at 0.93-1.00 where the model is near chance"),
    ("WHY IT FAILS AT LENGTH", "neu", "One readout fits every length", "the trained readout saw only short padding; the oscillator edge is a readout that stays valid longer"),
    ("TRAINED ON LONG PADDING", "neg", "Long padding from the first step: nothing learns", "14 of 15 seeds per arm stay at chance; a curriculum (8, 16, 32) fixes it, 15/15 learn"),
    ("TRAINED ON LONG PADDING", "neg", "The oscillator advantage is gone", "4x the trained length: oscillators 0.53, GRU cell 0.71; -0.178 [-0.334, -0.021]"),
    ("TRAINED ON LONG PADDING", "neg", "Without the memory the oscillators do not learn", "memory off: oscillators learn in 3 of 15 seeds, GRU cell in 15 of 15"),
    ("NEXT", "todo", "Re-check the associative-recall advantage", "same controls (memory off, readout confound); owner decision"),
]
ICON = {"pos": "✓", "neg": "✕", "neu": "•", "todo": "…"}
LABEL = {"pos": "positive", "neg": "negative", "neu": "diagnostic", "todo": "next"}


def journey() -> str:
    w, x0, cw = 880, 70, 780
    y, parts, last = 70, [], None
    for chapter, status, title, detail in JOURNEY:
        if chapter != last:
            y += 14
            parts.append(f'<text class="ch" x="{x0 + 22}" y="{y}">{escape(chapter)}</text>')
            y += 14
            last = chapter
        h = 56
        cy = y + h / 2
        parts.append(f'<rect class="card" x="{x0 + 22}" y="{y}" width="{cw}" height="{h}" rx="10"/>')
        parts.append(f'<circle class="{status} ring" cx="{x0}" cy="{cy}" r="11" stroke-width="3"/>')
        parts.append(f'<text x="{x0}" y="{cy + 4.5}" text-anchor="middle" '
                     f'style="fill:#fff;font:700 13px system-ui,sans-serif">{ICON[status]}</text>')
        parts.append(f'<text class="t1" x="{x0 + 40}" y="{y + 23}">{escape(title)}</text>')
        parts.append(f'<text class="t3" x="{x0 + cw + 10}" y="{y + 23}" text-anchor="end">{LABEL[status]}</text>')
        parts.append(f'<text class="t3" x="{x0 + 40}" y="{y + 42}">{escape(detail)}</text>')
        y += h + 10
    hgt = y + 20
    rail = f'<line class="rail" x1="{x0}" y1="96" x2="{x0}" y2="{y - 40}" stroke-width="2"/>'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {hgt}" width="{w}" height="{hgt}" '
            f'role="img" aria-label="ChordNet research journey">{STYLE}'
            f'<rect class="bg" width="{w}" height="{hgt}" rx="12"/>'
            f'<text class="h" x="{x0 - 22}" y="42">Research journey</text>'
            f'<text class="t3" x="{w - 30}" y="42" text-anchor="end">✓ positive  ✕ negative  • diagnostic  … next</text>'
            f'{rail}{"".join(parts)}</svg>')


# Temporal XOR, F1 cells: fixed hold g2 = 32, padding g1 = g3 (15-seed means)
PAD = [0, 32, 64, 96]
SERIES = [  # (label, class, dashed, values)
    ("Oscillators: model", "s1", False, [1.000, 0.940, 0.832, 0.612]),
    ("GRU cell: model", "s2", False, [0.996, 0.691, 0.516, 0.521]),
    ("Oscillators: pooled probe", "s1", True, [1.000, 0.999, 0.993, 0.939]),
    ("GRU cell: pooled probe", "s2", True, [1.000, 0.998, 0.992, 0.981]),
]


def xor_chart() -> str:
    w, h = 880, 440
    l, r, t, b = 70, 250, 70, 380
    ymin, ymax = 0.4, 1.0
    X = lambda p: l + (r_ - l) * p / 96  # noqa: E731
    r_ = w - r
    Y = lambda v: b - (b - t) * (v - ymin) / (ymax - ymin)  # noqa: E731
    out = []
    for v in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        out.append(f'<line class="grid" x1="{l}" x2="{r_}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>')
        out.append(f'<text class="t3" x="{l - 10}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>')
    out.append(f'<line class="axis" x1="{l}" x2="{r_}" y1="{Y(0.5):.1f}" y2="{Y(0.5):.1f}" stroke-dasharray="2 4"/>')
    out.append(f'<text class="t3" x="{l + 6}" y="{Y(0.5) - 6:.1f}">chance</text>')
    for p in PAD:
        out.append(f'<text class="t3" x="{X(p):.1f}" y="{b + 22}" text-anchor="middle">{p}</text>')
    out.append(f'<text class="t3" x="{(l + r_) / 2:.1f}" y="{b + 44}" text-anchor="middle">'
               f'distractors before the first bit and after the second (each side); 32 between the bits</text>')
    ends = []
    for label, cls, dashed, vals in SERIES:
        pts = " ".join(f"{X(p):.1f},{Y(v):.1f}" for p, v in zip(PAD, vals))
        dash = ' stroke-dasharray="6 5"' if dashed else ""
        out.append(f'<polyline class="{cls}" points="{pts}" fill="none" stroke-width="2"{dash} style="fill:none"/>')
        for p, v in zip(PAD, vals):
            shape = (f'<rect class="{cls} ring" x="{X(p) - 4.5:.1f}" y="{Y(v) - 4.5:.1f}" width="9" height="9" stroke-width="2"/>'
                     if dashed else f'<circle class="{cls} ring" cx="{X(p):.1f}" cy="{Y(v):.1f}" r="4.5" stroke-width="2"/>')
            out.append(f'<g><title>{escape(label)}, padding {p}: {v:.3f}</title>{shape}</g>')
        ends.append([Y(vals[-1]), label, vals[-1]])
    ends.sort()
    for i in range(1, len(ends)):  # keep end labels apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 18)
    for yy, label, v in ends:
        out.append(f'<text class="t2" x="{r_ + 14}" y="{yy + 4:.1f}">{escape(label)} {v:.2f}</text>')
    legend = (f'<line class="axis" x1="{l}" x2="{l + 26}" y1="52" y2="52" stroke-width="2"/>'
              f'<text class="t3" x="{l + 32}" y="56">model accuracy</text>'
              f'<line class="axis" x1="{l + 150}" x2="{l + 176}" y1="52" y2="52" stroke-width="2" stroke-dasharray="6 5"/>'
              f'<text class="t3" x="{l + 182}" y="56">one linear probe fitted on all lengths (the information is still there)</text>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-label="Temporal XOR accuracy versus padding length">{STYLE}'
            f'<rect class="bg" width="{w}" height="{h}" rx="12"/>'
            f'<text class="h" x="{l - 40}" y="32">Temporal XOR: accuracy vs padding (15 seeds)</text>'
            f'{legend}{"".join(out)}</svg>')


if __name__ == "__main__":
    (OUT / "research-journey.svg").write_text(journey(), encoding="utf-8")
    (OUT / "xor-padding.svg").write_text(xor_chart(), encoding="utf-8")
    print("wrote", OUT / "research-journey.svg", OUT / "xor-padding.svg")
