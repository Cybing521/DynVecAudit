#!/usr/bin/env python3
"""Build Fig. 1 (DynVecAudit Three-Act Mechanism Strip) in editable zero-blue PPTX.

Design goals (aligned with PVLDB Vol. 20 systems/benchmark Figure 1 conventions):
  - 7.20 x 2.86 in canvas (1:1 two-column print width), white background, Arial font
  - Top banner summarizing suite scope (7 codebases / 8 backends, 5,772 runs + 2,400 replays)
  - Three side-by-side visual mechanism panels (a) Quality Floor, (b) Silent Placement, (c) Budget Pacing
  - Zero blue colors: charcoal/ink (#1F2328), muted coral (#C24B56 / #FCE8EA) for failure/trap,
    muted teal (#2F868D / #E1F3F1) for clean/audited mechanism, crisp soft gray (#F2F3F5) headers
  - Exports PPTX -> LibreOffice vector PDF + 400 dpi PNG
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "latex" / "figures"

INK = RGBColor(0x1F, 0x23, 0x28)
MUTED = RGBColor(0x5A, 0x60, 0x69)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HDR_BG = RGBColor(0xF2, 0xF3, 0xF5)
CORAL = RGBColor(0xC2, 0x4B, 0x56)
CORAL_BG = RGBColor(0xFC, 0xE8, 0xEA)
TEAL = RGBColor(0x2F, 0x86, 0x8D)
TEAL_BG = RGBColor(0xE1, 0xF3, 0xF1)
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
) -> None:
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    if dash:
        conn.line.dash_style = MSO_LINE_DASH_STYLE.DASH


def add_polyline(slide, pts: list[tuple[float, float]], *, color: RGBColor, width_pt: float = 1.65) -> None:
    fb = slide.shapes.build_freeform(Inches(pts[0][0]), Inches(pts[0][1]))
    fb.add_line_segments([(Inches(x), Inches(y)) for x, y in pts[1:]], close=False)
    shp = fb.convert_to_shape()
    shp.fill.background()
    shp.line.color.rgb = color
    shp.line.width = Pt(width_pt)


def build_panel_shell(slide, x: float, title: str, check_tag: str) -> None:
    w = 2.28
    add_rect(slide, x, 0.40, w, 2.40, fill=WHITE, border=INK, line_pt=0.9)
    add_rect(slide, x, 0.40, w, 0.27, fill=HDR_BG, border=INK, line_pt=0.9)
    add_txt(slide, x + 0.06, 0.41, 1.56, 0.25, [(title, 8.7, True, False, INK)], align="left")
    add_rect(
        slide, x + w - 0.64, 0.44, 0.58, 0.19,
        [(check_tag, 7.2, True, False, INK)],
        fill=WHITE, border=INK, line_pt=0.65, ml=0.01, mr=0.01, mt=0.0, mb=0.0,
    )


def build() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(7.20)
    prs.slide_height = Inches(2.86)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    add_rect(slide, 0.0, 0.0, 7.20, 2.86, fill=WHITE, border=None)

    # Top unifying banner (single clean centered line)
    add_rect(
        slide, 0.06, 0.05, 7.08, 0.28,
        [([
            ("DynVecAudit", False, True, False, INK),
            ("  |  7 Codebases / 8 Backends  |  Exact Segment-Flow MILP  |  5,772 Runs + 2,400 Replays (100K–10M, 128–960-d)", False, False, False, INK),
        ], 7.35, False, False, INK)],
        fill=HDR_BG, border=INK, line_pt=0.9, ml=0.02, mr=0.02,
    )

    # =========================================================================
    # Panel (a): Quality Floor (Check Q)
    # =========================================================================
    xa = 0.06
    build_panel_shell(slide, xa, "(a) Quality Floor", "Check Q")

    px0, px1 = xa + 0.40, xa + 2.18
    py0, py1 = 0.80, 1.98
    y_floor = 1.46

    # Shaded late collapse region (t = 25..40)
    add_rect(slide, xa + 1.44, y_floor, px1 - (xa + 1.44), py1 - y_floor, fill=CORAL_BG, border=None)
    add_txt(slide, xa + 1.44, 1.80, 0.74, 0.17, [("Late collapse", 6.6, True, True, CORAL)], align="center")

    # Axes
    add_line(slide, px0, py0, px0, py1, color=INK, width_pt=0.9)
    add_line(slide, px0, py1, px1, py1, color=INK, width_pt=0.9)
    add_txt(slide, xa + 0.02, 0.92, 0.36, 0.90, [("Recall\n@10", 6.9, True, False, INK)], align="center")
    add_txt(slide, px0 + 0.10, py1 + 0.03, 1.60, 0.16, [("Stream Windows (t = 1..40)", 7.0, False, False, MUTED)], align="center")

    # Threshold dashed line
    add_line(slide, px0, y_floor, px1, y_floor, color=CORAL, width_pt=0.95, dash=True)
    add_txt(slide, px0 + 0.04, y_floor - 0.16, 1.05, 0.15, [("0.965 Floor (95% win)", 6.8, True, False, CORAL)], align="left")

    # IVF curve
    add_polyline(slide, [(px0 + 0.03, 0.91), (xa + 0.95, 0.92), (xa + 1.55, 0.93), (px1 - 0.04, 0.94)], color=TEAL, width_pt=1.7)
    add_txt(slide, px0 + 0.04, 0.75, 0.95, 0.14, [("IVF (compliant)", 7.0, True, False, TEAL)], align="left")

    # Graph curve (drops below floor in late third while mean >= 0.95)
    add_polyline(slide, [(px0 + 0.03, 1.03), (xa + 0.88, 1.11), (xa + 1.38, 1.32), (xa + 1.78, 1.66), (px1 - 0.04, 1.77)], color=CORAL, width_pt=1.7)
    add_txt(slide, xa + 1.08, 0.98, 1.08, 0.27, [("Graph (mean >= 0.95\n45/163 miss floor)", 6.6, True, False, CORAL)], align="right")

    add_rect(
        slide, xa + 0.08, 2.27, 2.12, 0.44,
        [
            ("Naive match: 12/17 winner flips", 7.1, False, False, CORAL),
            ("Floor-matched: IVF CPU, Graph p99", 7.1, True, False, TEAL),
        ],
        fill=HDR_BG, border=INK, line_pt=0.75, ml=0.02, mr=0.02,
    )

    # =========================================================================
    # Panel (b): Silent Placement (Check P)
    # =========================================================================
    xb = 2.46
    build_panel_shell(slide, xb, "(b) Silent Placement", "Check P")

    add_rect(slide, xb + 0.10, 0.76, 2.08, 0.70, fill=WHITE, border=INK, line_pt=0.85, dash=True)
    add_txt(slide, xb + 0.12, 0.78, 2.04, 0.16, [("Physical Core (Shared L1/L2 & Units)", 6.85, True, False, INK)], align="center")
    add_rect(
        slide, xb + 0.16, 0.98, 0.94, 0.41,
        [("HT-0: Target Engine", 6.9, True, False, TEAL), ("1t pinned benchmark", 6.5, False, False, INK)],
        fill=TEAL_BG, border=TEAL, line_pt=0.85, ml=0.02, mr=0.02,
    )
    add_rect(
        slide, xb + 1.18, 0.98, 0.94, 0.41,
        [("HT-1: Sibling Load", 6.9, True, False, CORAL), ("Contention / GEMV", 6.5, False, False, INK)],
        fill=CORAL_BG, border=CORAL, line_pt=0.85, ml=0.02, mr=0.02,
    )

    add_rect(
        slide, xb + 0.10, 1.54, 1.00, 0.64,
        [
            ("Standard Check", 6.8, False, False, MUTED),
            ("wall/CPU = 1.00", 7.4, True, False, CORAL),
            ("Blind to HT! (Missed)", 6.7, True, False, CORAL),
        ],
        fill=CORAL_BG, border=CORAL, line_pt=0.85, ml=0.02, mr=0.02,
    )
    add_rect(
        slide, xb + 1.18, 1.54, 1.00, 0.64,
        [
            ("17.6 ms GEMV Probe", 6.7, False, False, MUTED),
            ("Probe: >= 1.46x", 7.4, True, False, TEAL),
            ("Caught (AUC 1.00)", 6.7, True, False, TEAL),
        ],
        fill=TEAL_BG, border=TEAL, line_pt=0.85, ml=0.02, mr=0.02,
    )

    add_rect(
        slide, xb + 0.08, 2.27, 2.12, 0.44,
        [
            ("HT pressure: CPU 1.4–2.0x, p99 3.3–31x", 6.9, False, False, CORAL),
            ("Silently reverses 4/6 scheduler near-ties", 7.0, True, False, INK),
        ],
        fill=HDR_BG, border=INK, line_pt=0.75, ml=0.02, mr=0.02,
    )

    # =========================================================================
    # Panel (c): Budget Pacing (Checks C, S, H)
    # =========================================================================
    xc = 4.86
    build_panel_shell(slide, xc, "(c) Budget Pacing", "C, S, H")

    add_txt(slide, xc + 0.08, 0.74, 2.12, 0.16, [("9-Block Horizon (j = 1..9, Budget B = 5)", 6.9, True, False, INK)], align="center")

    slot_x0 = xc + 0.14
    sw = 0.19
    sgap = 0.032
    greedy_slots = {0, 1, 2, 3, 4}
    paced_slots = {0, 2, 4, 6, 8}

    add_txt(slide, xc + 0.14, 0.96, 2.04, 0.16, [("Greedy (PQ): spent early -> 62.5% GCR", 6.85, True, False, CORAL)], align="left")
    ry_g = 1.15
    for i in range(9):
        sx = slot_x0 + i * (sw + sgap)
        used = i in greedy_slots
        add_rect(
            slide, sx, ry_g, sw, 0.21,
            [(str(i + 1), 6.9, True, False, WHITE if used else MUTED)],
            fill=CORAL if used else WHITE,
            border=CORAL if used else MUTED,
            line_pt=0.75, dash=(not used), ml=0.0, mr=0.0, mt=0.0, mb=0.0,
        )

    add_txt(slide, xc + 0.14, 1.46, 2.04, 0.16, [("Paced (cap Bj/8): reacts -> 86.9% (+24.4 pp)", 6.75, True, False, TEAL)], align="left")
    ry_p = 1.65
    for i in range(9):
        sx = slot_x0 + i * (sw + sgap)
        used = i in paced_slots
        add_rect(
            slide, sx, ry_p, sw, 0.21,
            [(str(i + 1), 6.9, True, False, WHITE if used else MUTED)],
            fill=TEAL if used else WHITE,
            border=TEAL if used else MUTED,
            line_pt=0.75, dash=(not used), ml=0.0, mr=0.0, mt=0.0, mb=0.0,
        )

    x_tsw = slot_x0 + 5 * (sw + sgap) - sgap / 2.0
    add_line(slide, x_tsw, 1.12, x_tsw, 1.40, color=INK, width_pt=1.2, dash=True)
    add_line(slide, x_tsw, 1.62, x_tsw, 1.95, color=INK, width_pt=1.2, dash=True)
    tsw_lbl = [("t", False, True, True, CORAL), ("sw", True, True, False, CORAL), (" (Hotspot shift)", False, True, False, CORAL)]
    add_txt(slide, x_tsw - 0.56, 1.98, 1.24, 0.18, [(tsw_lbl, 6.9, True, False, CORAL)], align="center")

    add_rect(
        slide, xc + 0.08, 2.27, 2.12, 0.44,
        [
            ("Leakage (+34.6 pp) -> -0.7 pp under audit", 6.85, False, False, MUTED),
            ("Where +51.9 | When +24.4 | Oracle +5.8 pp", 6.85, True, False, TEAL),
        ],
        fill=HDR_BG, border=INK, line_pt=0.75, ml=0.02, mr=0.02,
    )

    pptx_path = FIG_DIR / "fig1_framework.pptx"
    prs.save(str(pptx_path))
    print(f"Saved {pptx_path}")

    subprocess.run(
        ["/opt/homebrew/bin/soffice", "--headless", "--convert-to", "pdf", "--outdir", str(FIG_DIR), str(pptx_path)],
        check=True,
    )
    pdf_path = FIG_DIR / "fig1_framework.pdf"
    png_prefix = FIG_DIR / "fig1_framework"
    subprocess.run(
        ["/opt/homebrew/bin/pdftoppm", "-png", "-r", "400", "-singlefile", str(pdf_path), str(png_prefix)],
        check=True,
    )
    print(f"Rendered {pdf_path} and {png_prefix}.png")


if __name__ == "__main__":
    build()
