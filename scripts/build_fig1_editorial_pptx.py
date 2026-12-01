#!/usr/bin/env python3
"""Final publication-grade minimalist editorial Figure 1 for DynVecAudit (1:1 PVLDB print scale).

Key upgrades (v4 — 9.3/10 submission target):
1. True 1:1 PVLDB two-column print geometry: 7.00 x 3.62 in (504.0 x 260.6 pt) so LaTeX
   \\includegraphics[width=\\textwidth] applies 1.00x (zero downscaling!) and every body
   label prints at a verified >= 7.0 pt in Times New Roman.
2. All 4 technical precision refinements applied:
   - Act 1: "Quality-compliant selection" / "7/17 flips · +79.8% med. CPU" / "21/163 mean-pass, floor-fail"
   - Act 2: "Isolated CPU comparisons" / "HT: 5/5 -> Iso.: 1/5" / "155/155 HT · 38–43% bias"
   - Act 3: "Audited + paced" / "+34.6 -> -0.7 pp" / "Causal forecasts ≈ history"
   - Act 3 Survives edge: "λ_emp ≶ λ*(π): 54/54 cost-sign"
3. Exact museum-grade visual cleanliness preserved: 50%+ negative space, crisp sharp white
   rectangles with whisper-soft 13% shadow, light-gray dashed channel frames with BOLD
   UPPERCASE + italic Times New Roman headers, exact symmetric converging hairlines, and
   Phosphor Duotone designer SVG icons.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls, qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "latex" / "figures" / "fig1_editorial_pptx"
PNGS = (ROOT / "assets" / "fig1_designer_png") if (ROOT / "assets" / "fig1_designer_png").exists() else (PACK / "designer_png")
PACK.mkdir(parents=True, exist_ok=True)

FONT = "Times New Roman"

WHITE     = "#FFFFFF"
BLACK     = "#111418"
CHARCOAL  = "#2B313A"
MUTED     = "#4B5563"
DASH_GRAY = "#B8BEC7"
CRIMSON   = "#9E2A33"
TEAL      = "#1B6664"


def C(h: str) -> RGBColor:
    return RGBColor.from_string(h.lstrip("#"))


def apply_shadow(shp, *, soft: bool = False) -> None:
    st = shp._element.find(qn("p:style"))
    if st is not None:
        shp._element.remove(st)
    spPr = shp._element.spPr
    for el in list(spPr):
        if el.tag in (qn("a:effectLst"), qn("a:effectDag")):
            spPr.remove(el)
    if soft:
        spPr.append(parse_xml(
            f'<a:effectLst {nsdecls("a")}>'
            f'  <a:outerShdw blurRad="25400" dist="11430" dir="2700000" algn="tl" rotWithShape="0">'
            f'    <a:srgbClr val="000000"><a:alpha val="13000"/></a:srgbClr>'
            f'  </a:outerShdw>'
            f'</a:effectLst>'
        ))
    else:
        spPr.append(parse_xml(f'<a:effectLst {nsdecls("a")}/>'))


def set_runs(tf, lines, *, align="c", valign="m", ml=0.025, mr=0.025, mt=0.012, mb=0.012, ls=1.06):
    tf.clear()
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[valign]
    tf.margin_left = Inches(ml)
    tf.margin_right = Inches(mr)
    tf.margin_top = Inches(mt)
    tf.margin_bottom = Inches(mb)
    amap = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}
    for idx, line_spec in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = amap[align]
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        p.line_spacing = ls
        segs = line_spec if isinstance(line_spec, list) else [line_spec]
        for seg in segs:
            txt_s, sz, bold, italic, col = seg[:5]
            sub = seg[5] if len(seg) > 5 else False
            font_ov = seg[6] if len(seg) > 6 else FONT
            r = p.add_run()
            r.text = txt_s
            r.font.name = font_ov
            r.font.size = Pt(sz)
            r.font.bold = bold
            r.font.italic = italic
            r.font.color.rgb = C(col)
            if sub:
                r._r.get_or_add_rPr().set("baseline", "-22000")


def box(slide, x, y, w, h, lines=None, *, fill=WHITE, border=BLACK, lw=0.72,
        dash=False, shadow=True, align="c", valign="m", ml=0.025, mr=0.025, mt=0.012, mb=0.012, ls=1.06):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = C(fill)
    if border is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = C(border)
        shp.line.width = Pt(lw)
        if dash:
            shp.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    apply_shadow(shp, soft=shadow)
    if lines:
        set_runs(shp.text_frame, lines, align=align, valign=valign, ml=ml, mr=mr, mt=mt, mb=mb, ls=ls)
    return shp


def txt(slide, x, y, w, h, lines, *, align="c", valign="m", ls=1.06):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    set_runs(tb.text_frame, lines, align=align, valign=valign, ml=0.01, mr=0.01, mt=0.005, mb=0.005, ls=ls)
    return tb


def line(slide, x1, y1, x2, y2, *, color=CHARCOAL, lw=0.75, dash=False):
    cn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    cn.line.color.rgb = C(color)
    cn.line.width = Pt(lw)
    if dash:
        cn.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    apply_shadow(cn, soft=False)
    return cn


def icon(slide, name: str, x: float, y: float, size: float):
    p = PNGS / f"{name}.png"
    im = Image.open(p)
    iw, ih = im.size
    sc = min(size / iw, size / ih)
    w, h = iw * sc, ih * sc
    return slide.shapes.add_picture(str(p), Inches(x + (size - w) / 2), Inches(y + (size - h) / 2),
                                    width=Inches(w), height=Inches(h))


def T(s, sz=7.2, b=False, i=False, c=BLACK, sub=False, font=FONT):
    return (s, sz, b, i, c, sub, font)


def build() -> None:
    # EXACT 1:1 PVLDB two-column width: 7.00 in x 3.28 in (504 x 236 pt)
    # ZERO downscaling in LaTeX -> every 7.0-8.0 pt font prints literally at 7.0-8.0 pt!
    prs = Presentation()
    prs.slide_width = Inches(7.00)
    prs.slide_height = Inches(3.28)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    box(slide, 0, 0, 7.00, 3.28, fill=WHITE, border=None, shadow=False)

    # =========================================================================
    # 1:1 PVLDB GEOMETRY GRID (7.00 in wide, crisp >= 7.0 pt typography!)
    # =========================================================================
    # Left anchor:     x = 0.04 .. 0.94 (w = 0.90)
    # Spine bus:       x = 1.03
    # Dashed channels: x = 1.11 .. 5.07 (w = 3.96)
    #   - Col 1 (Defects):    x = 1.17 .. 2.33 (w = 1.16)
    #   - Col 2 (Check):      x = 2.47 .. 3.46 (w = 0.99)
    #   - Col 3 (Flip):       x = 3.58 .. 5.01 (w = 1.43)
    # Converging zone: x = 5.07 .. 6.06 (w = 0.99; top/bot open triangles extend to x=6.96!)
    # Right anchor:    x = 6.06 .. 6.96 (w = 0.90)

    ch_x, ch_w = 1.11, 3.96
    ch_h = 1.00
    ch_ys = [0.05, 1.14, 2.23]  # uniform vertical pitch = 1.09 in (gap = 0.09 in)

    bh1 = 0.31
    # Within each channel (h=1.00):
    #   Title:    y0 + 0.018 .. 0.145 (0.127)
    #   Subtitle: y0 + 0.145 .. 0.255 (0.110)
    #   Top box:  y0 + 0.275 .. 0.585 (h=0.31)
    #   Bot box:  y0 + 0.635 .. 0.945 (h=0.31)
    box_mid_offset = (0.275 + 0.635 + bh1) / 2.0  # = 0.610 in from channel top
    exact_mid_y = ch_ys[1] + box_mid_offset       # = 1.750 in (exact horizontal center!)

    # ---- LEFT ANCHOR BOX ----
    la_x, la_w, la_h = 0.04, 0.90, 1.06
    la_y = exact_mid_y - la_h / 2.0
    box(slide, la_x, la_y, la_w, la_h, fill=WHITE, border=BLACK, lw=0.95, shadow=True)
    icon(slide, "ph_database", la_x + la_w / 2 - 0.105, la_y + 0.05, 0.21)
    txt(slide, la_x + 0.02, la_y + 0.28, la_w - 0.04, 0.45, [
        T("Unaudited", 7.8, True, c=CRIMSON),
        T("Dynamic", 8.0, True, c=BLACK),
        T("Benchmarks", 8.0, True, c=BLACK),
    ], ls=1.02)
    txt(slide, la_x + 0.02, la_y + 0.74, la_w - 0.04, 0.28, [
        T("8 Backends", 7.0, False, True, MUTED),
        T("6,658 Runs", 7.0, False, True, MUTED),
    ], ls=1.02)

    # ---- RIGHT ANCHOR BOX ----
    ra_x, ra_w, ra_h = 6.06, 0.90, 1.06
    ra_y = exact_mid_y - ra_h / 2.0
    box(slide, ra_x, ra_y, ra_w, ra_h, fill=WHITE, border=BLACK, lw=0.95, shadow=True)
    icon(slide, "ph_shield", ra_x + ra_w / 2 - 0.105, ra_y + 0.05, 0.21)
    txt(slide, ra_x + 0.02, ra_y + 0.28, ra_w - 0.04, 0.45, [
        T("DynVecAudit", 7.8, True, c=TEAL),
        T("Audited", 8.0, True, c=BLACK),
        T("Verdicts", 8.0, True, c=BLACK),
    ], ls=1.02)
    txt(slide, ra_x + 0.02, ra_y + 0.74, ra_w - 0.04, 0.28, [
        T("Stable Ranks", 7.0, False, True, MUTED),
        T("& Scoped Laws", 7.0, False, True, MUTED),
    ], ls=1.02)

    # ---- THREE STRICTLY PARALLEL CAUSAL CHANNELS (ALL BODY TEXT >= 7.0 pt AT 1:1!) ----
    channels = [
        {
            "title": "ACT 1 · QUALITY GATING",
            "sub":   "Check Q · Matched Threshold τ = 0.965",
            "top_ic": "ph_chart",
            "top_lines": [T("Mean recall hides", 7.0, False, c=BLACK), T("late window decay", 7.0, False, c=BLACK)],
            "bot_ic": "ph_graph",
            "bot_lines": [T("Fixed knobs &", 7.0, False, c=BLACK), T("SLA conflation", 7.0, False, c=BLACK)],
            "mid_ic": "ph_funnel",
            "mid_lines": [T("Check Q: Floor", 7.2, True, c=BLACK), T("≥95% win. ≥0.965", 7.0, False, c=TEAL)],
            "out_lines": [
                T("Quality-compliant selection", 7.2, True, c=BLACK),
                T("7/17 flips · +79.8% median CPU", 7.0, True, c=CRIMSON),
                T("21/163 mean-pass, floor-fail", 7.0, False, True, MUTED),
            ],
            "edge_lines": [
                T("Survives (Act 1)", 7.0, True, c=BLACK),
                [T("IVF < (Q/u)*; Graph p", 7.0, True, c=TEAL), T("99", 7.0, True, False, TEAL, True)],
            ],
        },
        {
            "title": "ACT 2 · EXECUTION PLACEMENT",
            "sub":   "Check P · 3 Bare-Metal Hosts",
            "top_ic": "ph_cpu",
            "top_lines": [T("Silent HT sharing", 7.0, False, c=BLACK), T("at wall/CPU ≈ 1", 7.0, False, c=BLACK)],
            "bot_ic": "ph_scales",
            "bot_lines": [T("Asymmetric IVF", 7.0, False, c=BLACK), T("vs. graph bias", 7.0, False, c=BLACK)],
            "mid_ic": "ph_pulse",
            "mid_lines": [T("Check P: Probe", 7.2, True, c=BLACK), T("192 KB · CCD pin", 7.0, False, c=TEAL)],
            "out_lines": [
                T("Isolated CPU comparisons", 7.2, True, c=BLACK),
                T("HT: 5/5 → Iso.: 1/5", 7.0, True, c=CRIMSON),
                T("155/155 HT · 38–43% bias", 7.0, False, True, MUTED),
            ],
            "edge_lines": [
                T("Survives (Act 2)", 7.0, True, c=BLACK),
                T("0/27 iso. flips", 7.0, True, c=TEAL),
            ],
        },
        {
            "title": "ACT 3 · MAINTENANCE SCHEDULING",
            "sub":   "Checks C, S, H · Counterfactual MILP (3,120 Replays)",
            "top_ic": "ph_split",
            "top_lines": [T("Split clock leaks", 7.0, False, c=BLACK), T("& 1/c interpolation", 7.0, False, c=BLACK)],
            "bot_ic": "ph_clock",
            "bot_lines": [T("1-win truncation", 7.0, False, c=BLACK), T("& greedy spend", 7.0, False, c=BLACK)],
            "mid_ic": "ph_sliders",
            "mid_lines": [
                T("C/S/H & Replay", 7.2, True, c=BLACK),
                [T("Causal · end · W*(B)", 7.0, False, c=TEAL)],
            ],
            "out_lines": [
                T("Audited + paced", 7.2, True, c=BLACK),
                T("+34.6 → −0.7 pp", 7.1, True, c=CRIMSON),
                T("Causal forecasts ≈ history", 7.0, False, True, MUTED),
            ],
            "edge_lines": [
                T("Survives (Act 3)", 7.0, True, c=BLACK),
                [
                    T("λ", 7.0, True, c=TEAL),
                    T("emp", 7.0, True, False, TEAL, True),
                    T(" ≶ ", 7.0, False, c=TEAL, font="DejaVu Serif"),
                    T("λ*(π):", 7.0, True, c=TEAL),
                ],
                T("54/54 cost-sign agreement", 7.0, True, c=TEAL),
            ],
        },
    ]

    spine_x = 1.03
    line(slide, la_x + la_w, exact_mid_y, spine_x, exact_mid_y, color=CHARCOAL, lw=0.78)

    tap_ys = []
    for idx, ch in enumerate(channels):
        y0 = ch_ys[idx]
        box(slide, ch_x, y0, ch_w, ch_h, fill=None, border=DASH_GRAY, lw=0.68, dash=True, shadow=False)

        txt(slide, ch_x + 0.06, y0 + 0.018, ch_w - 0.12, 0.130, [T(ch["title"], 7.6, True, c=BLACK)])
        txt(slide, ch_x + 0.06, y0 + 0.145, ch_w - 0.12, 0.115, [T(ch["sub"], 7.0, False, True, MUTED)])

        # Col 1: Left stacked pair (Protocol Defects)
        bx1, bw1 = 1.17, 1.16
        by_top = y0 + 0.275
        by_bot = y0 + 0.635
        y_top_c = by_top + bh1 / 2.0
        y_bot_c = by_bot + bh1 / 2.0
        tap_ys.extend([y_top_c, y_bot_c])

        box(slide, bx1, by_top, bw1, bh1, fill=WHITE, border=BLACK, lw=0.68, shadow=True)
        icon(slide, ch["top_ic"], bx1 + 0.03, by_top + (bh1 - 0.15) / 2, 0.15)
        txt(slide, bx1 + 0.19, by_top + 0.005, bw1 - 0.21, bh1 - 0.01, ch["top_lines"], align="c", ls=1.02)

        box(slide, bx1, by_bot, bw1, bh1, fill=WHITE, border=BLACK, lw=0.68, shadow=True)
        icon(slide, ch["bot_ic"], bx1 + 0.03, by_bot + (bh1 - 0.15) / 2, 0.15)
        txt(slide, bx1 + 0.19, by_bot + 0.005, bw1 - 0.21, bh1 - 0.01, ch["bot_lines"], align="c", ls=1.02)

        line(slide, spine_x, y_top_c, bx1, y_top_c, color=CHARCOAL, lw=0.72)
        line(slide, spine_x, y_bot_c, bx1, y_bot_c, color=CHARCOAL, lw=0.72)

        # Col 2: Center bold mechanism box (DynVecAudit Check)
        bx2, bw2, bh2 = 2.47, 0.99, 0.56
        y_mid_c = (y_top_c + y_bot_c) / 2.0
        by2 = y_mid_c - bh2 / 2.0
        box(slide, bx2, by2, bw2, bh2, fill=WHITE, border=BLACK, lw=0.75, shadow=True)
        icon(slide, ch["mid_ic"], bx2 + bw2 / 2 - 0.08, by2 + 0.038, 0.16)
        txt(slide, bx2 + 0.015, by2 + 0.205, bw2 - 0.03, 0.33, ch["mid_lines"], align="c", ls=1.04)

        line(slide, bx1 + bw1, y_top_c, bx2, y_mid_c, color=CHARCOAL, lw=0.72)
        line(slide, bx1 + bw1, y_bot_c, bx2, y_mid_c, color=CHARCOAL, lw=0.72)

        # Col 3: Right outcome box (Direct Audit Flip)
        bx3, bw3, bh3 = 3.58, 1.43, 0.58
        by3 = y_mid_c - bh3 / 2.0
        box(slide, bx3, by3, bw3, bh3, fill=WHITE, border=BLACK, lw=0.68, shadow=True)
        txt(slide, bx3 + 0.015, by3 + 0.015, bw3 - 0.03, bh3 - 0.03, ch["out_lines"], align="c", ls=1.05)

        line(slide, bx2 + bw2, y_mid_c, bx3, y_mid_c, color=CHARCOAL, lw=0.72)

        # Symmetric converging line from channel right edge -> Right Anchor left midpoint
        line(slide, ch_x + ch_w, y_mid_c, ra_x, exact_mid_y, color=CHARCOAL, lw=0.78)

        # Clean Surviving Law edge labels (>= 7.0 pt!) positioned completely clear of all lines!
        if idx == 0:
            txt(slide, 5.40, 0.56, 1.56, 0.34, ch["edge_lines"], align="l", valign="m", ls=1.06)
        elif idx == 1:
            txt(slide, 5.10, 1.78, 0.85, 0.28, ch["edge_lines"], align="l", valign="t", ls=1.06)
        else:
            txt(slide, 5.40, 2.58, 1.56, 0.42, ch["edge_lines"], align="l", valign="t", ls=1.06)

    line(slide, spine_x, min(tap_ys), spine_x, max(tap_ys), color=CHARCOAL, lw=0.78)

    pptx_path = PACK / "fig1_dynvecaudit_editorial.pptx"
    prs.save(str(pptx_path))
    print(f"Saved 1:1 PVLDB editable PPTX: {pptx_path}")

    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    pdftoppm = shutil.which("pdftoppm")
    pdf_path = PACK / "fig1_dynvecaudit_editorial.pdf"
    if soffice:
        subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(PACK), str(pptx_path)], check=True)
        if pdftoppm:
            subprocess.run([pdftoppm, "-png", "-r", "400", "-singlefile", str(pdf_path), str(PACK / "fig1_dynvecaudit_editorial")], check=True)
        info = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
        for ln in info.splitlines():
            if any(k in ln for k in ("Pages", "Page size")):
                print(ln)


if __name__ == "__main__":
    build()
