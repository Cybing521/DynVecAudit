#!/usr/bin/env python3
"""Build Flagship Fig. 1 (DynVecAudit Architecture + Three-Act Mechanism Strip) in zero-blue PPTX.

Size: 7.20 x 3.88 in (1:1 two-column print width, crisp Arial >= 7.0 pt across all elements).
Top band: 4-stage end-to-end architecture pipeline (Streams -> Dual Planes -> 5 Checks -> Verdicts)
Bottom band: 3 equal visual mechanism strips ((a) Quality Floor, (b) Silent Placement, (c) Budget Pacing)
             including proportional orthogonal headroom bar in (c).
Zero blue colors: charcoal (#1F2328), muted coral (#C24B56/#FCE8EA), muted teal (#2F868D/#E1F3F1),
muted amber (#C7722B/#FDF1E6), neutral grays (#F2F3F5/#E5E7EB).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "latex" / "figures"

INK = RGBColor(0x1F, 0x23, 0x28)
MUTED = RGBColor(0x55, 0x5B, 0x64)
LIGHT_LINE = RGBColor(0xC8, 0xCC, 0xD2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HDR_BG = RGBColor(0xF2, 0xF3, 0xF5)
BUS_BG = RGBColor(0xE6, 0xE8, 0xEC)
CORAL = RGBColor(0xC2, 0x4B, 0x56)
CORAL_BG = RGBColor(0xFC, 0xE8, 0xEA)
TEAL = RGBColor(0x2F, 0x86, 0x8D)
TEAL_BG = RGBColor(0xE1, 0xF3, 0xF1)
AMBER = RGBColor(0xC4, 0x71, 0x28)
AMBER_BG = RGBColor(0xFD, 0xF0, 0xE2)
FONT = "Arial"


def _add_runs(p, spec, sz: float, bold: bool, italic: bool, color: RGBColor) -> None:
    if isinstance(spec, str):
        segs = [(spec, False, bold, italic, color)]
    else:
        segs = spec
    for text, is_sub, b_ov, i_ov, c_ov in segs:
        run = p.add_run()
        run.text = text
        run.font.name = FONT
        run.font.size = Pt(sz)
        run.font.bold = b_ov
        run.font.italic = i_ov
        run.font.color.rgb = c_ov
        if is_sub:
            rPr = run._r.get_or_add_rPr()
            rPr.set("baseline", "-25000")


def _set_text(
    tf,
    lines: list[tuple[object, float, bool, bool, RGBColor]],
    align: str = "center",
    valign=MSO_ANCHOR.MIDDLE,
    ml: float = 0.03,
    mr: float = 0.03,
    mt: float = 0.01,
    mb: float = 0.01,
) -> None:
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(ml)
    tf.margin_right = Inches(mr)
    tf.margin_top = Inches(mt)
    tf.margin_bottom = Inches(mb)
    amap = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}
    for idx, (spec, sz, bold, italic, col) in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = amap[align]
        p.space_before = Pt(0.2)
        p.space_after = Pt(0.2)
        _add_runs(p, spec, sz, bold, italic, col)


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    lines: list[tuple[object, float, bool, bool, RGBColor]] | None = None,
    *,
    fill: RGBColor | None = WHITE,
    border: RGBColor | None = INK,
    line_pt: float = 0.85,
    dash: bool = False,
    align: str = "center",
    valign=MSO_ANCHOR.MIDDLE,
    ml: float = 0.03,
    mr: float = 0.03,
    mt: float = 0.01,
    mb: float = 0.01,
):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if border is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = border
        shp.line.width = Pt(line_pt)
        if dash:
            shp.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    if lines:
        _set_text(shp.text_frame, lines, align=align, valign=valign, ml=ml, mr=mr, mt=mt, mb=mb)
    return shp


def add_txt(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    lines: list[tuple[object, float, bool, bool, RGBColor]],
    *,
    align: str = "center",
    valign=MSO_ANCHOR.MIDDLE,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    _set_text(tb.text_frame, lines, align=align, valign=valign, ml=0.01, mr=0.01, mt=0.0, mb=0.0)
    return tb


def add_line(
    slide,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: RGBColor = INK,
    width_pt: float = 0.9,
    dash: bool = False,
    arrow: bool = False,
) -> None:
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    if dash:
        conn.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    if arrow:
        ln = conn.line._get_or_add_ln()
        ln.append(parse_xml(f'<a:tailEnd {nsdecls("a")} type="triangle" w="sm" len="med"/>'))


def add_polyline(slide, pts: list[tuple[float, float]], *, color: RGBColor, width_pt: float = 1.75) -> None:
    fb = slide.shapes.build_freeform(Inches(pts[0][0]), Inches(pts[0][1]))
    fb.add_line_segments([(Inches(x), Inches(y)) for x, y in pts[1:]], close=False)
    shp = fb.convert_to_shape()
    shp.fill.background()
    shp.line.color.rgb = color
    shp.line.width = Pt(width_pt)


def build_panel_shell(slide, x: float, title: str, check_tag: str) -> None:
    w = 2.28
    y0 = 1.24
    h = 2.58
    add_rect(slide, x, y0, w, h, fill=WHITE, border=INK, line_pt=0.95)
    add_rect(slide, x, y0, w, 0.29, fill=HDR_BG, border=INK, line_pt=0.95)
    add_txt(slide, x + 0.07, y0 + 0.01, 1.54, 0.27, [(title, 9.2, True, False, INK)], align="left")
    add_rect(
        slide, x + w - 0.66, y0 + 0.045, 0.59, 0.20,
        [(check_tag, 7.4, True, False, INK)],
        fill=WHITE, border=INK, line_pt=0.7, ml=0.01, mr=0.01, mt=0.0, mb=0.0,
    )


def build() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(7.20)
    prs.slide_height = Inches(3.88)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    add_rect(slide, 0.0, 0.0, 7.20, 3.88, fill=WHITE, border=None)

    # =========================================================================
    # TOP ARCHITECTURE PIPELINE BAND (y = 0.05 .. 1.11)
    # =========================================================================
    add_rect(slide, 0.06, 0.05, 7.08, 1.06, fill=WHITE, border=INK, line_pt=0.9, dash=True)
    add_rect(
        slide, 0.14, 0.09, 6.92, 0.21,
        [([
            ("DynVecAudit", False, True, False, INK),
            ("  —  End-to-End Evaluation & Auditing Pipeline (6,244 Bare-Metal + 233 Cloud-GT Runs, 3,120 Replays, 100K–10M)", False, False, False, INK),
        ], 7.4, False, False, INK)],
        fill=HDR_BG, border=None,
    )

    # Stage 1: Workload Streams (x=0.14, w=1.42)
    add_rect(slide, 0.14, 0.34, 1.42, 0.71, fill=WHITE, border=INK, line_pt=0.85)
    add_txt(slide, 0.16, 0.36, 1.38, 0.20, [("1. Workload Streams", 7.8, True, False, INK)], align="center")
    # Mini stream bar icon
    for bi, (bx, bw, fc) in enumerate([(0.24, 0.34, HDR_BG), (0.62, 0.40, TEAL_BG), (1.06, 0.40, CORAL_BG)]):
        lbl = ["Drift", "CRUD", "Real"][bi]
        add_rect(slide, bx, 0.58, bw, 0.18, [(lbl, 6.7, True, False, INK)], fill=fc, border=INK, line_pt=0.55, ml=0.0, mr=0.0)
    add_txt(slide, 0.16, 0.80, 1.38, 0.22, [("SIFT/GIST/Wiki/CLINC", 6.8, False, False, MUTED)], align="center")

    add_line(slide, 1.56, 0.695, 1.72, 0.695, color=INK, width_pt=1.0, arrow=True)

    # Stage 2: Dual Execution Planes (x=1.74, w=2.14)
    add_rect(slide, 1.74, 0.34, 2.14, 0.71, fill=WHITE, border=INK, line_pt=0.85)
    add_txt(slide, 1.76, 0.36, 2.10, 0.20, [("2. Dual Execution Planes", 7.8, True, False, INK)], align="center")
    add_rect(
        slide, 1.81, 0.58, 0.96, 0.41,
        [("Bare-Metal Harness", 6.8, True, False, TEAL), ("8 Backends (IVF/Graph)", 6.3, False, False, INK)],
        fill=TEAL_BG, border=TEAL, line_pt=0.7, ml=0.01, mr=0.01,
    )
    add_rect(
        slide, 2.85, 0.58, 0.96, 0.41,
        [("Exact CF Replay", 6.8, True, False, AMBER), ("MILP + 16-Sh. Bridge", 6.3, False, False, INK)],
        fill=AMBER_BG, border=AMBER, line_pt=0.7, ml=0.01, mr=0.01,
    )

    add_line(slide, 3.88, 0.695, 4.04, 0.695, color=INK, width_pt=1.0, arrow=True)

    # Stage 3: Five Audit Checks (x=4.06, w=1.72)
    add_rect(slide, 4.06, 0.34, 1.72, 0.71, fill=WHITE, border=INK, line_pt=0.85)
    add_txt(slide, 4.08, 0.36, 1.68, 0.20, [("3. Five Audit Checks", 7.8, True, False, INK)], align="center")
    gates = [("Q", CORAL_BG, CORAL), ("P", CORAL_BG, CORAL), ("C", HDR_BG, INK), ("S", TEAL_BG, TEAL), ("H", TEAL_BG, TEAL)]
    for gi, (gch, gbg, gbd) in enumerate(gates):
        gx = 4.13 + gi * 0.32
        add_rect(slide, gx, 0.59, 0.28, 0.21, [(gch, 7.6, True, False, gbd)], fill=gbg, border=gbd, line_pt=0.75, ml=0.0, mr=0.0)
    add_txt(slide, 4.08, 0.83, 1.68, 0.19, [("Floor | Pin | Cadence | Split | End", 6.6, False, False, MUTED)], align="center")

    add_line(slide, 5.78, 0.695, 5.94, 0.695, color=INK, width_pt=1.0, arrow=True)

    # Stage 4: Audited Verdicts (x=5.96, w=1.10)
    add_rect(
        slide, 5.96, 0.34, 1.10, 0.71,
        [("4. Audited", 7.8, True, False, TEAL), ("Verdicts", 7.8, True, False, TEAL), ("Stable Rankings", 6.6, False, False, INK)],
        fill=TEAL_BG, border=TEAL, line_pt=0.85, ml=0.01, mr=0.01,
    )

    # Vertical connector stem from pipeline into the 3 mechanism panels
    add_line(slide, 1.20, 1.11, 1.20, 1.23, color=INK, width_pt=0.95, arrow=True)
    add_line(slide, 3.60, 1.11, 3.60, 1.23, color=INK, width_pt=0.95, arrow=True)
    add_line(slide, 6.00, 1.11, 6.00, 1.23, color=INK, width_pt=0.95, arrow=True)

    # =========================================================================
    # PANEL (a): QUALITY FLOOR (x = 0.06, y = 1.24 .. 3.82)
    # =========================================================================
    xa = 0.06
    build_panel_shell(slide, xa, "(a) Quality Floor", "Check Q")

    px0, px1 = xa + 0.44, xa + 2.18
    py0, py1 = 1.74, 2.86
    y_floor = 2.38

    # Phase dividers (Early | Mid | Late)
    for tx in [xa + 1.02, xa + 1.60]:
        add_line(slide, tx, py0, tx, py1, color=LIGHT_LINE, width_pt=0.65, dash=True)
    add_txt(slide, px0, 1.56, 0.58, 0.14, [("Early", 6.8, True, False, MUTED)], align="center")
    add_txt(slide, xa + 1.02, 1.56, 0.58, 0.14, [("Mid", 6.8, True, False, MUTED)], align="center")
    add_txt(slide, xa + 1.60, 1.56, 0.58, 0.14, [("Late", 6.8, True, False, MUTED)], align="center")

    # Shaded late collapse zone
    add_rect(slide, xa + 1.44, y_floor, px1 - (xa + 1.44), py1 - y_floor, fill=CORAL_BG, border=None)
    add_txt(slide, xa + 1.46, 2.67, 0.70, 0.17, [("Late collapse", 6.8, True, True, CORAL)], align="center")

    # Axes & explicit ticks
    add_line(slide, px0, py0, px0, py1, color=INK, width_pt=0.95)
    add_line(slide, px0, py1, px1, py1, color=INK, width_pt=0.95)
    add_txt(slide, xa + 0.03, py0 - 0.06, 0.39, 0.16, [("1.00", 6.8, False, False, INK)], align="right")
    add_txt(slide, xa + 0.03, y_floor - 0.08, 0.39, 0.16, [("0.965", 6.8, True, False, CORAL)], align="right")
    add_txt(slide, xa + 0.03, py1 - 0.10, 0.39, 0.16, [("0.90", 6.8, False, False, INK)], align="right")
    add_txt(slide, xa + 0.03, 2.04, 0.39, 0.24, [("Recall", 6.9, True, False, MUTED)], align="right")
    add_txt(slide, px0 + 0.06, py1 + 0.03, 1.64, 0.16, [("Stream Windows (t = 1..40)", 7.2, False, False, MUTED)], align="center")

    # Floor dashed line
    add_line(slide, px0, y_floor, px1, y_floor, color=CORAL, width_pt=1.0, dash=True)
    add_txt(slide, px0 + 0.04, y_floor - 0.16, 1.08, 0.15, [("Floor (95% windows)", 6.8, True, False, CORAL)], align="left")

    # IVF curve & Graph curve
    add_polyline(slide, [(px0 + 0.03, 1.82), (xa + 1.00, 1.83), (xa + 1.60, 1.84), (px1 - 0.04, 1.85)], color=TEAL, width_pt=1.8)
    add_txt(slide, px0 + 0.05, 1.69, 1.05, 0.14, [("IVF (100% att.)", 7.0, True, False, TEAL)], align="left")

    add_polyline(slide, [(px0 + 0.03, 1.96), (xa + 0.94, 2.06), (xa + 1.42, 2.26), (xa + 1.82, 2.56), (px1 - 0.04, 2.64)], color=CORAL, width_pt=1.8)
    add_txt(slide, xa + 1.00, 1.92, 1.16, 0.28, [("Graph (matched 0.965:\n21/163 miss floor)", 6.6, True, False, CORAL)], align="right")

    # Verdict box
    add_rect(
        slide, xa + 0.08, 3.16, 2.12, 0.56,
        [
            ("Matched 0.965: 7/17 flips (+79.8% CPU)", 6.9, False, False, CORAL),
            ("Q/u < (Q/u)*: IVF CPU; Graph iso-p99", 7.0, True, False, TEAL),
        ],
        fill=HDR_BG, border=INK, line_pt=0.8, ml=0.02, mr=0.02,
    )

    # =========================================================================
    # PANEL (b): SILENT PLACEMENT (x = 2.46, y = 1.24 .. 3.82)
    # =========================================================================
    xb = 2.46
    build_panel_shell(slide, xb, "(b) Silent Placement", "Check P")

    # Physical core schematic
    add_rect(slide, xb + 0.10, 1.60, 2.08, 0.80, fill=WHITE, border=INK, line_pt=0.85, dash=True)
    add_txt(slide, xb + 0.12, 1.62, 2.04, 0.16, [("Physical Core (HT Sibling Pair)", 7.2, True, False, INK)], align="center")
    add_rect(
        slide, xb + 0.16, 1.81, 0.94, 0.36,
        [("HT-0: Engine (1t)", 7.0, True, False, TEAL)],
        fill=TEAL_BG, border=TEAL, line_pt=0.85, ml=0.01, mr=0.01,
    )
    add_rect(
        slide, xb + 1.18, 1.81, 0.94, 0.36,
        [("HT-1: Contention", 7.0, True, False, CORAL)],
        fill=CORAL_BG, border=CORAL, line_pt=0.85, ml=0.01, mr=0.01,
    )
    # Shared bus bar at bottom of core
    add_rect(
        slide, xb + 0.16, 2.21, 1.96, 0.15,
        [("Shared L1 / L2 Cache & Exec Units", 6.5, True, False, INK)],
        fill=BUS_BG, border=INK, line_pt=0.65, ml=0.0, mr=0.0, mt=0.0, mb=0.0,
    )

    # Detector comparison cards
    add_rect(
        slide, xb + 0.10, 2.46, 1.00, 0.62,
        [
            ("Usual Check", 7.0, False, False, MUTED),
            ("wall/CPU = 1.00", 7.6, True, False, CORAL),
            ("Blind to HT!", 7.1, True, False, CORAL),
        ],
        fill=CORAL_BG, border=CORAL, line_pt=0.85, ml=0.02, mr=0.02,
    )
    add_rect(
        slide, xb + 1.18, 2.46, 1.00, 0.62,
        [
            ("192 KB GEMV Probe", 6.8, False, False, MUTED),
            ("Probe >= 1.46x", 7.4, True, False, TEAL),
            ("HT AUC 1.00", 7.0, True, False, TEAL),
        ],
        fill=TEAL_BG, border=TEAL, line_pt=0.85, ml=0.02, mr=0.02,
    )

    add_rect(
        slide, xb + 0.08, 3.16, 2.12, 0.56,
        [
            ("CPU 1.30–2.58x, p99 3.3–31x (0/374 iso FP)", 6.8, False, False, CORAL),
            ("Fixed c=2 flips 1/5->5/5 (135/135 HT TPR)", 6.9, True, False, INK),
        ],
        fill=HDR_BG, border=INK, line_pt=0.8, ml=0.02, mr=0.02,
    )

    # =========================================================================
    # PANEL (c): BUDGET PACING (x = 4.86, y = 1.24 .. 3.82)
    # =========================================================================
    xc = 4.86
    build_panel_shell(slide, xc, "(c) Budget Pacing", "C, S, H")

    add_txt(slide, xc + 0.08, 1.58, 2.12, 0.16, [("9-Block Schedule Horizon (Budget B = 5)", 7.1, True, False, INK)], align="center")

    slot_x0 = xc + 0.14
    sw = 0.19
    sgap = 0.032
    greedy_slots = {0, 1, 2, 3, 4}
    paced_slots = {0, 2, 4, 6, 8}

    add_txt(slide, xc + 0.14, 1.77, 2.04, 0.16, [("Greedy (PQ): spent early -> 62.5% GCR", 7.0, True, False, CORAL)], align="left")
    ry_g = 1.95
    for i in range(9):
        sx = slot_x0 + i * (sw + sgap)
        used = i in greedy_slots
        add_rect(
            slide, sx, ry_g, sw, 0.20,
            [(str(i + 1), 7.0, True, False, WHITE if used else MUTED)],
            fill=CORAL if used else WHITE,
            border=CORAL if used else MUTED,
            line_pt=0.75, dash=(not used), ml=0.0, mr=0.0, mt=0.0, mb=0.0,
        )

    add_txt(slide, xc + 0.14, 2.23, 2.04, 0.16, [("Paced (cap Bj/8): reacts -> 86.9% (+24.4 pp)", 6.9, True, False, TEAL)], align="left")
    ry_p = 2.41
    for i in range(9):
        sx = slot_x0 + i * (sw + sgap)
        used = i in paced_slots
        add_rect(
            slide, sx, ry_p, sw, 0.20,
            [(str(i + 1), 7.0, True, False, WHITE if used else MUTED)],
            fill=TEAL if used else WHITE,
            border=TEAL if used else MUTED,
            line_pt=0.75, dash=(not used), ml=0.0, mr=0.0, mt=0.0, mb=0.0,
        )

    x_tsw = slot_x0 + 5 * (sw + sgap) - sgap / 2.0
    add_line(slide, x_tsw, 1.92, x_tsw, 2.18, color=INK, width_pt=1.2, dash=True)
    add_line(slide, x_tsw, 2.38, x_tsw, 2.66, color=INK, width_pt=1.2, dash=True)
    tsw_lbl = [("t", False, True, True, CORAL), ("sw", True, True, False, CORAL), (" shift", False, True, False, CORAL)]
    add_txt(slide, x_tsw - 0.36, 2.65, 0.80, 0.16, [(tsw_lbl, 6.9, True, False, CORAL)], align="center")

    # Sequential decomposition stacked proportional bar (total 92.7% = 10.6 + 51.9 + 24.4 + 5.8)
    bx0, bw_tot, by, bh = xc + 0.14, 2.00, 2.86, 0.22
    segs = [
        (10.6 / 92.7, "10.6", HDR_BG, INK, 6.4),
        (51.9 / 92.7, "Where +51.9", TEAL_BG, TEAL, 6.8),
        (24.4 / 92.7, "When +24.4", AMBER_BG, AMBER, 6.7),
        (5.8 / 92.7, "5.8", BUS_BG, MUTED, 5.4),
    ]
    cx_bar = bx0
    for frac, txt, fc, tc, fsz in segs:
        seg_w = bw_tot * frac
        add_rect(slide, cx_bar, by, seg_w, bh, [(txt, fsz, True, False, tc)], fill=fc, border=INK, line_pt=0.65, ml=0.0, mr=0.0, mt=0.0, mb=0.0)
        cx_bar += seg_w

    add_rect(
        slide, xc + 0.08, 3.16, 2.12, 0.56,
        [
            ("Leakage +34.6 pp -> -0.7 pp under audit", 7.1, False, False, MUTED),
            ("Xeon bridge: 9.3–14.0% CPU saved (35/39)", 7.0, True, False, TEAL),
        ],
        fill=HDR_BG, border=INK, line_pt=0.8, ml=0.02, mr=0.02,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pptx_path = FIG_DIR / "fig1_framework.pptx"
    prs.save(str(pptx_path))
    print(f"Saved {pptx_path}")

    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    pdftoppm = shutil.which("pdftoppm")
    pdf_path = FIG_DIR / "fig1_framework.pdf"
    png_prefix = FIG_DIR / "fig1_framework"
    if soffice:
        subprocess.run(
            [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(FIG_DIR), str(pptx_path)],
            check=True,
        )
        if pdftoppm:
            subprocess.run(
                [pdftoppm, "-png", "-r", "400", "-singlefile", str(pdf_path), str(png_prefix)],
                check=True,
            )
            print(f"Rendered {pdf_path} and {png_prefix}.png")
        else:
            print(f"Rendered {pdf_path} (pdftoppm not found; skipped PNG preview)")
    else:
        print(f"soffice/libreoffice not found; saved editable {pptx_path} (skipping PDF conversion)")


if __name__ == "__main__":
    build()
