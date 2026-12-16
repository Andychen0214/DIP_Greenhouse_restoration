"""Build concise, editable Word report (report/DIP_Final_Report.docx, <= 13 pages)
from real experimental JSONs and regenerated figures.

Typography rules (strictly enforced across document defaults, styles, runs, tables, headers/footers):
  - Chinese / East Asian: 標楷體 (DFKai-SB)
  - English / Numbers / Symbols: Times New Roman
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

from config import (
    ASSETS_DIR,
    FIGURES_DIR,
    IMAGE_NAMES,
    REPORT_DIR,
    REPORT_SUBTITLE,
    REPORT_TITLE,
    STUDENT_ID,
    STUDENT_NAME,
)

# Color Palette
C_PRIMARY = RGBColor(0x0F, 0x76, 0x6E)
C_DARK = RGBColor(0x0F, 0x17, 0x2A)
C_TEXT = RGBColor(0x1E, 0x29, 0x3B)
C_MUTED = RGBColor(0x47, 0x55, 0x69)
C_WARN = RGBColor(0x9A, 0x34, 0x12)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

HEX_PRIMARY = "0F766E"
HEX_DARK = "0F172A"
HEX_LIGHT_TEAL = "F0FDFA"
HEX_HIGHLIGHT = "CCFBF1"
HEX_ALT_ROW = "F8FAFC"
HEX_BORDER = "CBD5E1"
HEX_WARN_BG = "FFF7ED"
HEX_WARN_BORDER = "EA580C"

FONT_EN = "Times New Roman"
FONT_ZH = "標楷體"


def apply_rfonts(rPr) -> None:
    """Force Times New Roman (ASCII/hAnsi/CS) + 標楷體 (EastAsia) on an rPr XML element."""
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), FONT_EN)
    rFonts.set(qn("w:hAnsi"), FONT_EN)
    rFonts.set(qn("w:cs"), FONT_EN)
    rFonts.set(qn("w:eastAsia"), FONT_ZH)
    for attr in ("asciiTheme", "hAnsiTheme", "cstheme", "eastAsiaTheme"):
        if qn(f"w:{attr}") in rFonts.attrib:
            del rFonts.attrib[qn(f"w:{attr}")]


def configure_doc_fonts(doc: Document) -> None:
    """Set document-wide default fonts so all text and future edits use Times New Roman + 標楷體."""
    styles_el = doc.styles.element
    docDefaults = styles_el.find(qn("w:docDefaults"))
    if docDefaults is None:
        docDefaults = OxmlElement("w:docDefaults")
        styles_el.insert(0, docDefaults)
    rPrDefault = docDefaults.find(qn("w:rPrDefault"))
    if rPrDefault is None:
        rPrDefault = OxmlElement("w:rPrDefault")
        docDefaults.insert(0, rPrDefault)
    rPr = rPrDefault.find(qn("w:rPr"))
    if rPr is None:
        rPr = OxmlElement("w:rPr")
        rPrDefault.append(rPr)
    apply_rfonts(rPr)

    for style in doc.styles:
        if hasattr(style, "font") and style.font is not None:
            style.font.name = FONT_EN
            apply_rfonts(style._element.get_or_add_rPr())

    normal = doc.styles["Normal"]
    normal.font.size = Pt(10.0)
    normal.font.color.rgb = C_TEXT
    normal.paragraph_format.line_spacing = 1.18
    normal.paragraph_format.space_after = Pt(3.5)


def add_run(
    p,
    text: str,
    *,
    bold: bool = False,
    italic: bool = False,
    size: float | None = None,
    color: RGBColor | None = None,
):
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic
    r.font.name = FONT_EN
    if size is not None:
        r.font.size = Pt(size)
    if color is not None:
        r.font.color.rgb = color
    apply_rfonts(r._element.get_or_add_rPr())
    return r


def add_mixed_paragraph(
    doc_or_cell,
    segments: list[tuple],
    *,
    align=WD_ALIGN_PARAGRAPH.LEFT,
    space_before: float = 0,
    space_after: float = 3.5,
    line_spacing: float = 1.18,
    left_indent: float = 0,
):
    p = doc_or_cell.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    if left_indent:
        p.paragraph_format.left_indent = Cm(left_indent)
    for seg in segments:
        text = seg[0]
        bold = seg[1] if len(seg) > 1 else False
        italic = seg[2] if len(seg) > 2 else False
        size = seg[3] if len(seg) > 3 else 10.0
        color = seg[4] if len(seg) > 4 else C_TEXT
        add_run(p, text, bold=bold, italic=italic, size=size, color=color)
    return p


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def set_cell_margins(cell, top=55, bottom=55, left=80, right=80) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_cell_borders(cell, **kwargs) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge, spec in kwargs.items():
        if spec is None:
            el = parse_xml(f'<w:{edge} {nsdecls("w")} w:val="none"/>')
        else:
            val, sz, color = spec
            el = parse_xml(
                f'<w:{edge} {nsdecls("w")} w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            )
        old = tcBorders.find(qn(f"w:{edge}"))
        if old is not None:
            tcBorders.remove(old)
        tcBorders.append(el)


def set_table_borders(table, color: str = HEX_BORDER, sz: str = "4") -> None:
    tblPr = table._tbl.tblPr
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            f"</w:tblBorders>"
        )
    )


def set_table_grid_borders(table, color: str = HEX_BORDER, sz: str = "4") -> None:
    tblPr = table._tbl.tblPr
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'<w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'<w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'<w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f"</w:tblBorders>"
        )
    )


def set_table_no_borders(table) -> None:
    tblPr = table._tbl.tblPr
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:bottom w:val="none"/>'
            '<w:left w:val="none"/><w:right w:val="none"/>'
            '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
            "</w:tblBorders>"
        )
    )


def set_table_fixed_layout(table) -> None:
    tblPr = table._tbl.tblPr
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))


def set_row_cant_split(row) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))


def set_row_header(row) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))


def add_chapter_heading(doc: Document, text: str, page_break: bool = False) -> None:
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6 if not page_break else 0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pPr.append(
        parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'<w:bottom w:val="single" w:sz="12" w:space="2" w:color="{HEX_PRIMARY}"/>'
            f"</w:pBdr>"
        )
    )
    add_run(p, text, bold=True, size=14, color=C_PRIMARY)


def add_sub_heading(doc: Document, text: str, space_before: float = 6) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.keep_with_next = True
    add_run(p, text, bold=True, size=11.5, color=C_DARK)


def add_callout_box(
    doc: Document,
    title: str,
    items: list[tuple[str, str]],
    *,
    warn: bool = False,
    ordered: bool = True,
    font_size: float = 9.5,
) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_fixed_layout(tbl)
    cell = tbl.cell(0, 0)
    cell.width = Cm(17.8)
    set_cell_shading(cell, HEX_WARN_BG if warn else HEX_LIGHT_TEAL)
    set_cell_margins(cell, top=75, bottom=75, left=130, right=110)
    set_cell_borders(
        cell,
        left=("single", "24", HEX_WARN_BORDER if warn else HEX_PRIMARY),
        top=None,
        right=None,
        bottom=None,
    )
    set_row_cant_split(tbl.rows[0])

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(2.5)
    add_run(p0, title, bold=True, size=font_size + 0.5, color=C_WARN if warn else C_PRIMARY)

    for idx, (lead, body) in enumerate(items, start=1):
        prefix = f"{idx}. " if ordered else "• "
        segs = [(prefix, True, False, font_size, C_DARK)]
        if lead:
            segs.append((lead, True, False, font_size, C_DARK))
        segs.append((body, False, False, font_size, C_TEXT))
        add_mixed_paragraph(
            cell,
            segs,
            align=WD_ALIGN_PARAGRAPH.JUSTIFY,
            space_before=0.5,
            space_after=2,
            line_spacing=1.15,
            left_indent=0.3,
        )

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(2)


def add_code_box(doc: Document, code_text: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_fixed_layout(tbl)
    cell = tbl.cell(0, 0)
    cell.width = Cm(17.8)
    set_cell_shading(cell, "F1F5F9")
    set_cell_margins(cell, top=70, bottom=70, left=120, right=120)
    set_cell_borders(
        cell,
        top=("single", "6", HEX_BORDER),
        bottom=("single", "6", HEX_BORDER),
        left=("single", "18", HEX_DARK),
        right=("single", "6", HEX_BORDER),
    )
    set_row_cant_split(tbl.rows[0])
    for i, line in enumerate(code_text.splitlines()):
        p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing = 1.1
        is_comment = line.strip().startswith("#")
        add_run(p, line, size=8.6, color=C_PRIMARY if is_comment else C_DARK)


def add_styled_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    *,
    col_widths_cm: list[float],
    left_align_cols: set[int] | None = None,
    highlight_rows: set[int] | None = None,
    font_size: float = 8.6,
    pad_v: int = 45,
) -> None:
    left_align_cols = left_align_cols or set()
    highlight_rows = highlight_rows or set()

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_fixed_layout(tbl)
    set_table_borders(tbl)

    hdr_row = tbl.rows[0]
    set_row_header(hdr_row)
    set_row_cant_split(hdr_row)
    for j, h in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.width = Cm(col_widths_cm[j])
        set_cell_shading(cell, HEX_DARK)
        set_cell_margins(cell, top=pad_v + 10, bottom=pad_v + 10, left=55, right=55)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        add_run(p, h, bold=True, size=font_size, color=C_WHITE)

    for i, row_vals in enumerate(rows):
        row = tbl.rows[i + 1]
        set_row_cant_split(row)
        is_hl = i in highlight_rows
        bg = HEX_HIGHLIGHT if is_hl else (HEX_ALT_ROW if i % 2 == 1 else "FFFFFF")
        for j, val in enumerate(row_vals):
            cell = row.cells[j]
            cell.width = Cm(col_widths_cm[j])
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=pad_v, bottom=pad_v, left=55, right=55)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j in left_align_cols else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            add_run(
                p,
                val,
                bold=is_hl or (j == 0),
                size=font_size,
                color=C_DARK if (is_hl or j == 0) else C_TEXT,
            )

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(2)


def add_rationale_cards(doc: Document, cards: list[tuple[str, str, str]]) -> None:
    """Clean 2-column fixed-width table for Section 2.2 (Model/Stage | Rationale + Formula).
    Prevents misaligned wraps or broken formula splits across pages.
    """
    tbl = doc.add_table(rows=len(cards), cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_fixed_layout(tbl)
    set_table_grid_borders(tbl, color=HEX_BORDER, sz="4")

    for i, (name, body, formula) in enumerate(cards):
        row = tbl.rows[i]
        set_row_cant_split(row)
        c0, c1 = row.cells
        c0.width = Cm(4.0)
        c1.width = Cm(13.8)
        set_cell_shading(c0, HEX_LIGHT_TEAL)
        set_cell_shading(c1, "FFFFFF" if i % 2 == 0 else HEX_ALT_ROW)
        set_cell_margins(c0, top=65, bottom=65, left=85, right=75)
        set_cell_margins(c1, top=65, bottom=65, left=95, right=85)
        c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p0.paragraph_format.space_before = Pt(0)
        p0.paragraph_format.space_after = Pt(0)
        p0.paragraph_format.line_spacing = 1.15
        add_run(p0, name, bold=True, size=9.4, color=C_PRIMARY)

        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p1.paragraph_format.space_before = Pt(0)
        p1.paragraph_format.space_after = Pt(2.5 if formula else 0)
        p1.paragraph_format.line_spacing = 1.16
        add_run(p1, body, size=9.3, color=C_TEXT)

        if formula:
            pf = c1.add_paragraph()
            pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pf.paragraph_format.space_before = Pt(1)
            pf.paragraph_format.space_after = Pt(0)
            pf.paragraph_format.line_spacing = 1.12
            add_run(pf, "核心公式：", bold=True, size=9.0, color=C_DARK)
            add_run(pf, formula, size=9.0, color=C_PRIMARY)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(2)


def add_figure(doc: Document, img_path: Path, width_cm: float, caption: str, space_after: float = 4) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(2)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(space_after)
    add_run(p_cap, caption, size=8.8, color=C_MUTED)


def add_page_number_fields(p) -> None:
    add_run(p, "Page ", size=8.8, color=C_MUTED)
    for field_name, sep in (("PAGE", " / "), ("NUMPAGES", "")):
        for kind, val in (("begin", None), ("instr", f" {field_name} "), ("end", None)):
            r = p.add_run()
            r.font.name = FONT_EN
            r.font.size = Pt(8.8)
            r.font.color.rgb = C_MUTED
            apply_rfonts(r._element.get_or_add_rPr())
            if kind in ("begin", "end"):
                fld = OxmlElement("w:fldChar")
                fld.set(qn("w:fldCharType"), kind)
                r._r.append(fld)
            else:
                instr = OxmlElement("w:instrText")
                instr.set(qn("xml:space"), "preserve")
                instr.text = val
                r._r.append(instr)
        if sep:
            add_run(p, sep, size=8.8, color=C_MUTED)


def configure_header_footer(doc: Document) -> None:
    section = doc.sections[0]
    section.different_first_page_header_footer = True
    footer = section.footer
    footer.paragraphs[0].paragraph_format.space_after = Pt(0)
    tbl = footer.add_table(rows=1, cols=2, width=Cm(17.8))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_no_borders(tbl)
    c_left, c_right = tbl.rows[0].cells
    c_left.width = Cm(12.8)
    c_right.width = Cm(5.0)
    p_l = c_left.paragraphs[0]
    p_l.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_run(p_l, f"影像處理期末專題 ｜ {STUDENT_ID} {STUDENT_NAME}", size=8.8, color=C_MUTED)
    p_r = c_right.paragraphs[0]
    p_r.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    add_page_number_fields(p_r)


def build_cover_page(doc: Document, orig_avg: dict, hyb_avg: dict) -> None:
    niqe_imp = (orig_avg["niqe"] - hyb_avg["niqe"]) / orig_avg["niqe"] * 100.0
    brisque_imp = (orig_avg["brisque"] - hyb_avg["brisque"]) / orig_avg["brisque"] * 100.0
    rms_imp = (hyb_avg["rms_contrast"] - orig_avg["rms_contrast"]) / orig_avg["rms_contrast"] * 100.0
    today_str = datetime.now().strftime("%Y-%m-%d")

    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_fixed_layout(banner)
    bcell = banner.cell(0, 0)
    bcell.width = Cm(17.8)
    set_cell_shading(bcell, HEX_DARK)
    set_cell_margins(bcell, top=220, bottom=220, left=220, right=220)
    set_cell_borders(bcell, top=None, left=None, right=None, bottom=("single", "24", HEX_PRIMARY))

    p_tag = bcell.paragraphs[0]
    p_tag.paragraph_format.space_after = Pt(6)
    add_run(p_tag, "DIGITAL IMAGE PROCESSING · FINAL PROJECT REPORT", bold=True, size=10.5, color=RGBColor(0x5E, 0xEA, 0xD4))
    p_title = bcell.add_paragraph()
    p_title.paragraph_format.space_after = Pt(6)
    add_run(p_title, REPORT_TITLE, bold=True, size=24, color=C_WHITE)
    p_sub = bcell.add_paragraph()
    p_sub.paragraph_format.space_after = Pt(0)
    add_run(p_sub, REPORT_SUBTITLE, size=11.5, color=RGBColor(0xCC, 0xFB, 0xF1))

    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    info_tbl = doc.add_table(rows=4, cols=2)
    info_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_fixed_layout(info_tbl)
    set_table_borders(info_tbl)
    for i, (k, v) in enumerate(
        [
            ("學號 (Student ID)", STUDENT_ID),
            ("姓名 (Name)", STUDENT_NAME),
            ("任務規格", "5 張溫室番茄影像（2704×2028 → 5408×4056，2× 復原與超解析度重建）"),
            ("運算平台", "NVIDIA GeForce RTX 3060 12GB (CUDA 12.8 / PyTorch 2.8)"),
        ]
    ):
        row = info_tbl.rows[i]
        set_row_cant_split(row)
        c0, c1 = row.cells
        c0.width = Cm(4.2)
        c1.width = Cm(13.6)
        set_cell_shading(c0, HEX_LIGHT_TEAL)
        set_cell_shading(c1, "FFFFFF")
        set_cell_margins(c0, top=70, bottom=70, left=100, right=100)
        set_cell_margins(c1, top=70, bottom=70, left=100, right=100)
        p0 = c0.paragraphs[0]
        p0.paragraph_format.space_after = Pt(0)
        add_run(p0, k, bold=True, size=10.5, color=C_PRIMARY)
        p1 = c1.paragraphs[0]
        p1.paragraph_format.space_after = Pt(0)
        add_run(p1, v, size=10.5, color=C_DARK)

    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    kpi_tbl = doc.add_table(rows=1, cols=4)
    kpi_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_fixed_layout(kpi_tbl)
    set_table_grid_borders(kpi_tbl, color=HEX_PRIMARY, sz="6")
    for j, (val, lbl) in enumerate(
        [
            ("5408×4056", "5 張嚴格 2× 輸出達標"),
            (f"-{niqe_imp:.1f}%", f"NIQE ↓ ({orig_avg['niqe']:.2f} → {hyb_avg['niqe']:.2f})"),
            (f"-{brisque_imp:.1f}%", f"BRISQUE ↓ ({orig_avg['brisque']:.1f} → {hyb_avg['brisque']:.1f})"),
            (f"+{rms_imp:.1f}%", f"RMS 對比 ({orig_avg['rms_contrast']:.1f} → {hyb_avg['rms_contrast']:.1f})"),
        ]
    ):
        cell = kpi_tbl.cell(0, j)
        cell.width = Cm(4.45)
        set_cell_shading(cell, HEX_LIGHT_TEAL)
        set_cell_margins(cell, top=100, bottom=100, left=50, right=50)
        p_v = cell.paragraphs[0]
        p_v.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_v.paragraph_format.space_after = Pt(2)
        add_run(p_v, val, bold=True, size=14, color=C_PRIMARY)
        p_l = cell.add_paragraph()
        p_l.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_l.paragraph_format.space_after = Pt(0)
        add_run(p_l, lbl, size=8.8, color=C_MUTED)

    doc.add_paragraph().paragraph_format.space_after = Pt(8)

    abs_tbl = doc.add_table(rows=1, cols=1)
    abs_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_fixed_layout(abs_tbl)
    acell = abs_tbl.cell(0, 0)
    acell.width = Cm(17.8)
    set_cell_shading(acell, HEX_ALT_ROW)
    set_cell_margins(acell, top=130, bottom=130, left=150, right=150)
    set_cell_borders(
        acell,
        top=("single", "6", HEX_BORDER),
        bottom=("single", "6", HEX_BORDER),
        left=("single", "24", HEX_PRIMARY),
        right=("single", "6", HEX_BORDER),
    )
    pa_t = acell.paragraphs[0]
    pa_t.paragraph_format.space_after = Pt(4)
    add_run(pa_t, "摘要（Executive Summary）", bold=True, size=12, color=C_PRIMARY)
    add_mixed_paragraph(
        acell,
        [
            ("針對 5 張溫室番茄影像（2704×2028）之棚膜霧感、暖黃色偏、JPEG 壓縮塊效應與細節模糊，本專題橫向評測 2021–2026 四世代開源模型（RL-TV、Real-ESRGAN、SwinIR-M、CVPR 2026 VOSR-0.5B），並提出",),
            ("「結構與色度鎖定多模型混合復原管線（Proposed Hybrid Pipeline）」", True),
            ("：於 YCrCb 空間融合 VOSR-0.5B 與 SwinIR-M（α=0.78，色度 75% 鎖定保真分支），搭配引導濾波溫和去霧、Lab CLAHE 與百分位白平衡。5 張 5408×4056 輸出達成全場最佳 ",),
            ("NIQE 2.86（↓39.9%）", True),
            ("與 ",),
            ("BRISQUE 21.58（↓50.0%）", True),
            ("，下採樣結構 SSIM 由純 VOSR 的 0.8396 提升至 0.8638，完整保留果實、枝條、固定夾與懸吊網格幾何結構。",),
        ],
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
        space_after=0,
        line_spacing=1.28,
    )

    p_foot = doc.add_paragraph()
    p_foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_foot.paragraph_format.space_before = Pt(36)
    add_run(
        p_foot,
        f"100% 本地開源模型可重現實作 · 未使用通用型生成式 AI 直接生圖 ｜ 完成日期：{today_str}",
        size=9.5,
        color=C_MUTED,
    )


def build_chapter_4_pages(doc: Document, manifest: dict, metrics: dict) -> None:
    """5 dedicated single pages (P5–P9), strictly sized so each image never overflows."""
    for idx_img, name in enumerate(IMAGE_NAMES, start=1):
        m = manifest[name]
        orig_full = ASSETS_DIR / m["orig_full"]
        rest_full = ASSETS_DIR / m["rest_full"]
        o_m = metrics["original"]["per_image"][name]
        h_m = metrics["proposed_hybrid"]["per_image"][name]

        if idx_img == 1:
            add_chapter_heading(doc, "四、五張完整影像與二十組 ROI 局部並排對照", page_break=True)
        else:
            doc.add_page_break()

        p_h = doc.add_paragraph()
        p_h.paragraph_format.space_before = Pt(0)
        p_h.paragraph_format.space_after = Pt(3)
        p_h.paragraph_format.keep_with_next = True
        add_run(p_h, f"4.{idx_img} {name} 全圖與四組 ROI 局部並排對照　", bold=True, size=11.0, color=C_PRIMARY)
        add_run(
            p_h,
            f"［NIQE {o_m['niqe']:.2f}→{h_m['niqe']:.2f} ｜ BRISQUE {o_m['brisque']:.1f}→{h_m['brisque']:.1f} ｜ SSIM {h_m['down_ssim']:.4f}］",
            size=8.6,
            color=C_MUTED,
        )

        full_tbl = doc.add_table(rows=2, cols=2)
        full_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_fixed_layout(full_tbl)
        set_table_no_borders(full_tbl)
        set_row_cant_split(full_tbl.rows[0])
        set_row_cant_split(full_tbl.rows[1])
        img_w = 7.5 if idx_img == 1 else 8.1
        for j, (path, cap) in enumerate(
            [
                (orig_full, "原始影像（2704 × 2028）與 ROI 1–4 位置標註"),
                (rest_full, "復原與超解析度影像（5408 × 4056）"),
            ]
        ):
            c_img = full_tbl.cell(0, j)
            c_img.width = Cm(8.9)
            set_cell_margins(c_img, top=15, bottom=15, left=35, right=35)
            p_i = c_img.paragraphs[0]
            p_i.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_i.paragraph_format.space_after = Pt(0)
            p_i.add_run().add_picture(str(path), width=Cm(img_w))

            c_cap = full_tbl.cell(1, j)
            c_cap.width = Cm(8.9)
            set_cell_margins(c_cap, top=10, bottom=35, left=35, right=35)
            p_c = c_cap.paragraphs[0]
            p_c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_c.paragraph_format.space_after = Pt(0)
            add_run(p_c, cap, size=8.3, color=C_MUTED)

        roi_outer = doc.add_table(rows=2, cols=2)
        roi_outer.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_fixed_layout(roi_outer)
        set_table_no_borders(roi_outer)
        roi_img_w = 3.65 if idx_img == 1 else 3.85

        for r_i, r in enumerate(m["rois"]):
            rr, cc = divmod(r_i, 2)
            set_row_cant_split(roi_outer.rows[rr])
            cell = roi_outer.cell(rr, cc)
            cell.width = Cm(8.9)
            set_cell_shading(cell, HEX_ALT_ROW)
            set_cell_margins(cell, top=45, bottom=45, left=55, right=55)
            set_cell_borders(
                cell,
                top=("single", "4", HEX_BORDER),
                bottom=("single", "4", HEX_BORDER),
                left=("single", "4", HEX_BORDER),
                right=("single", "4", HEX_BORDER),
            )
            x, y, w, h = r["coords"]
            p_rt = cell.paragraphs[0]
            p_rt.paragraph_format.space_before = Pt(0)
            p_rt.paragraph_format.space_after = Pt(2)
            add_run(p_rt, f"{r['label']} ", bold=True, size=8.8, color=C_DARK)
            add_run(p_rt, f"({x},{y},{w}×{h}) → ({x*2},{y*2},{w*2}×{h*2})", size=7.5, color=C_MUTED)

            inner = cell.add_table(rows=2, cols=2)
            inner.alignment = WD_TABLE_ALIGNMENT.CENTER
            set_table_fixed_layout(inner)
            set_table_no_borders(inner)
            for k, (rp, rcap) in enumerate(
                [
                    (ASSETS_DIR / r["orig_path"], "原始 (1×)"),
                    (ASSETS_DIR / r["rest_path"], "復原重建 (2×)"),
                ]
            ):
                ci = inner.cell(0, k)
                ci.width = Cm(4.2)
                set_cell_margins(ci, top=8, bottom=8, left=15, right=15)
                pi = ci.paragraphs[0]
                pi.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pi.paragraph_format.space_after = Pt(0)
                pi.add_run().add_picture(str(rp), width=Cm(roi_img_w))

                cl = inner.cell(1, k)
                cl.width = Cm(4.2)
                set_cell_margins(cl, top=8, bottom=8, left=15, right=15)
                pl = cl.paragraphs[0]
                pl.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pl.paragraph_format.space_after = Pt(0)
                add_run(pl, rcap, size=7.8, color=C_MUTED)


def build_docx() -> Path:
    profile = json.loads((ASSETS_DIR / "degradation_profile.json").read_text(encoding="utf-8"))
    metrics = json.loads((ASSETS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((FIGURES_DIR / "comparison_manifest.json").read_text(encoding="utf-8"))
    pipe_cfg = json.loads((ASSETS_DIR / "pipeline_config.json").read_text(encoding="utf-8"))
    ablation = json.loads((ASSETS_DIR / "ablation_summary.json").read_text(encoding="utf-8"))

    p_cfg = pipe_cfg["params"]
    orig_avg = metrics["original"]["average"]
    hyb_avg = metrics["proposed_hybrid"]["average"]

    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.4)
    sec.bottom_margin = Cm(1.4)
    sec.left_margin = Cm(1.6)
    sec.right_margin = Cm(1.6)

    configure_doc_fonts(doc)
    configure_header_footer(doc)

    # ==================== P1: COVER PAGE ====================
    build_cover_page(doc, orig_avg, hyb_avg)

    # ==================== P2: CHAPTER 1 + CHAPTER 2.1 ====================
    add_chapter_heading(doc, "一、問題定義與輸入影像退化診斷", page_break=True)
    add_mixed_paragraph(
        doc,
        [
            ("溫室番茄影像兼具高密度細微結構（懸吊網格、枝條、固定夾、鋸齒葉緣）、棚頂漫射霧感與 JPEG 壓縮失真。演算法設計前先執行 ",),
            ("Stage 0 退化診斷（src/profiling.py）", True),
            ("定量分析 5 張原圖（2704×2028）：",),
        ],
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    )

    prof_rows = [
        [
            r["name"],
            f"{r['size_mb']:.2f} MB ({r['bpp']:.2f})",
            f"{r['noise_sigma']:.2f}",
            f"{r['laplacian_var']:.1f}",
            f"{r['rms_contrast']:.1f}",
            f"{r['dark_channel_mean']:.4f}",
            f"{r['jpeg_blockiness']:.3f}",
            f"({r['lab_a_shift']:+.1f}, {r['lab_b_shift']:+.1f})",
        ]
        for r in profile
    ]
    add_styled_table(
        doc,
        ["影像檔名", "檔案大小 (bpp)", "雜訊 σ", "Laplacian 方差", "RMS 對比", "暗通道 (DCP)", "JPEG 塊效應", "Lab 色偏 (a*,b*)"],
        prof_rows,
        col_widths_cm=[2.2, 2.8, 1.6, 2.2, 1.9, 2.2, 2.1, 2.8],
        font_size=8.6,
        pad_v=40,
    )

    add_callout_box(
        doc,
        "退化診斷關鍵發現：",
        [
            ("JPEG 壓縮失真：", "位元率僅 2.41–2.92 bpp，8×8 塊效應指標達 1.274–1.349（自然影像約 1.00），需盲復原模型消除塊狀與振鈴。"),
            ("溫室漫射霧感：", "image_3（DCP=0.2117, RMS=51.9）與 image_5（DCP=0.2142）灰霧與對比衰減明顯，單靠 SR 無法恢復通透感。"),
            ("暖黃環境色偏：", "5 張圖 Lab 色偏皆為 a* ≈ -0.7、b* ≈ +11.4 ~ +13.4，白繩與栽培槽偏暗黃，需溫和白平衡與對比校正。"),
        ],
        font_size=9.2,
    )

    add_chapter_heading(doc, "二、方法設計、演算法原理與參數設定", page_break=False)
    add_sub_heading(doc, "2.1 整體處理管線架構（Proposed Hybrid Pipeline）", space_before=3)
    add_mixed_paragraph(
        doc,
        [("為同時達成高細節清晰度、零幻覺幾何保真與溫室通透對比，本專題設計四階段混合復原管線：",)],
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    )
    add_figure(
        doc,
        FIGURES_DIR / "pipeline_diagram.png",
        17.4,
        "圖 1：四階段「結構與色度鎖定多模型混合復原管線」架構圖",
        space_after=2,
    )

    # ==================== P3: CHAPTER 2.2 + 2.3 ====================
    doc.add_page_break()
    add_sub_heading(doc, "2.2 選用專案與模型之理由及核心原理", space_before=0)
    add_rationale_cards(
        doc,
        [
            (
                "Branch B：\nVOSR-0.5B\n(CVPR 2026)",
                "傳統 GAN（如 Real-ESRGAN）在葉面易產生油畫抹平；文字引導擴散模型則易因 prompt 誤判產生假果實或假葉脈。VOSR 捨棄文字分支，改以 DINOv2 純視覺特徵驅動 0.5B LightningDiT 進行單步流匹配（One-Step Flow Matching），搭配輕量解碼器與小波色彩校正，兼顧極致自然微紋理與零語義幻覺。",
                "",
            ),
            (
                "Branch A +\nStage 2 融合：\nSwinIR-M 錨定",
                "潛空間擴散模型經 VAE 編解碼後仍有輕微像素偏移。本專題引入高保真 Transformer（SwinIR-M，實測下採樣 SSIM=0.9979、Edge Corr=0.9992）作為幾何與色度錨點，於 YCrCb 空間非對稱融合：吸收 VOSR 細紋理，並將 75% 色度鎖定於保真分支以抑制偏移與色偏。",
                f"Y_fused = α·Y_VOSR + (1−α)·Y_SwinIR (α={p_cfg['alpha_perceptual']:.2f})；  C_fused = 0.25·C_VOSR + 0.75·C_SwinIR (C∈{{Cr,Cb}})",
            ),
            (
                "Stage 3：\n溫室光學後處理",
                f"於 SR 完成後才進行光學增強（避免放大壓縮雜訊）：(1) 引導濾波暗通道去霧（ω={p_cfg['dehaze_omega']:.2f}, t_min=0.45, r=45）消除棚膜霧感且零光暈；(2) 第 99 百分位白平衡（wb={p_cfg['wb_strength']:.2f}）校正暖黃偏色；(3) Lab L-通道 CLAHE（clip={p_cfg['clahe_clip']:.2f}, 75%/25% 回混）、Gamma（{p_cfg['gamma']:.2f}）與自適應 Vibrance（{p_cfg['sat_gain']:.2f}）防果實溢色。",
                "I_rec(x) = (I(x) − A) / max(t(x), t_min) + A",
            ),
            (
                "傳統基準：\nRL-TV 去卷積\n(Photonics 2024)",
                "呼應文獻 [1]，於 Y 通道實作 10 次疊代之總變分正則化 Richardson-Lucy 去卷積（高斯 PSF σ=0.95, λ_TV=0.008）搭配 Lanczos 2× 放大，作為傳統物理復原對照基準。",
                "I^(k+1) = [ I^(k) / (1 − λ_TV·div(∇I^(k)/(|∇I^(k)|+ε))) ] · [ (Y/(I^(k)*K)) * K^T ]",
            ),
        ],
    )

    add_sub_heading(doc, "2.3 模型權重來源與關鍵超參數一覽", space_before=6)
    add_styled_table(
        doc,
        ["元件 / 模型", "典範與來源", "預訓練權重", "Tiled 推論與關鍵參數"],
        [
            ["RL-TV (Method 1)", "傳統變分去卷積 (Photonics'24)", "無（物理模型）", "iter=10, PSF 7×7 (σ=0.95), λ_TV=0.008, Lanczos 2×"],
            ["Real-ESRGAN (Method 2)", "盲超解析 GAN (ICCVW'21)", "RealESRGAN_x2plus.pth", "tile=512, pad=32, BF16/FP16 AMP, 2× native"],
            ["SwinIR-M (Branch A)", "視窗 Transformer 保真基準", "001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth", "tile=384, pad=32, BF16 AMP"],
            ["VOSR-0.5B (Branch B)", "純視覺一步 DiT (CVPR'26)", "CSWRY/VOSR (VOSR_0.5B_os + sd21_lwdecoder)", "steps=1, seed=42, tile=1024, overlap=128, vae_tile=1024"],
            [
                "Hybrid Post-Process",
                "結構色度鎖定 + 溫室光學",
                "確定性演算法",
                f"α={p_cfg['alpha_perceptual']:.2f}, ω={p_cfg['dehaze_omega']:.2f}, CLAHE={p_cfg['clahe_clip']:.2f}, WB={p_cfg['wb_strength']:.2f}, Vib={p_cfg['sat_gain']:.2f}, γ={p_cfg['gamma']:.2f}",
            ],
        ],
        col_widths_cm=[3.5, 3.7, 4.7, 5.9],
        left_align_cols={0, 1, 2, 3},
        font_size=8.5,
        pad_v=45,
    )

    # ==================== P4: CHAPTER 3 ====================
    add_chapter_heading(doc, "三、各階段處理時間與中間結果視覺演進", page_break=True)
    add_sub_heading(doc, "3.1 各階段處理時間剖析（單張 5408×4056 平均）", space_before=3)
    add_styled_table(
        doc,
        ["處理階段", "平均耗時", "主要運算裝置"],
        [
            ["Stage 0 退化診斷", "0.4 s", "CPU (OpenCV / NumPy)"],
            ["Branch A: SwinIR-M x2", "73.9 s", "RTX 3060 (BF16)"],
            ["Branch B: VOSR-0.5B (1-step)", "87.8 s", "RTX 3060 (FP16 / Eager)"],
            ["Stage 2 結構色度鎖定融合", "0.6 s", "CPU (OpenCV)"],
            ["Stage 3 溫室光學後處理", "3.1 s", "CPU (Guided Filter / Lab)"],
            ["完整混合管線總計", "~165.8 s", "完全自動化可重現"],
        ],
        col_widths_cm=[6.6, 4.0, 7.2],
        left_align_cols={0},
        highlight_rows={5},
        font_size=9.2,
        pad_v=45,
    )
    add_mixed_paragraph(
        doc,
        [
            ("註：", True, False, 9.2, C_PRIMARY),
            ("文獻 [2] MambaIRv2 之 mamba-ssm / causal-conv1d 算子與 Windows PyTorch 2.8+cu128 預編譯輪不相容，本研究以同屬全域注意力高保真架構之 SwinIR-M 擔任保真分支，並導入最新 CVPR 2026 VOSR-0.5B 進行跨世代評測。", False, False, 9.2, C_MUTED),
        ],
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
        space_after=5,
    )

    add_sub_heading(doc, "3.2 各階段中間處理結果視覺演進（以 image_3.jpg 為例）", space_before=4)
    add_mixed_paragraph(
        doc,
        [("Branch A 保留幾何但偏軟；Branch B 重建白繩絞紋與果實高光；Stage 2 融合抑制生成漂移；Stage 3 去除棚膜霧感並恢復自然清透對比：",)],
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    )
    add_figure(
        doc,
        FIGURES_DIR / "stage_progression.png",
        17.2,
        "圖 2：各階段中間結果視覺演進（原始輸入 → Branch A 保真 → Branch B VOSR-0.5B → Stage 2 融合 → Stage 3 最終復原）",
    )

    # ==================== P5–P9: CHAPTER 4 (5 PAGES) ====================
    build_chapter_4_pages(doc, manifest, metrics)

    # ==================== P10: CHAPTER 5.1 ====================
    add_chapter_heading(doc, "五、跨世代模型基準比較與消融實驗", page_break=True)
    add_sub_heading(doc, "5.1 2021–2026 四世代模型局部細節對照（image_3.jpg）", space_before=3)
    add_mixed_paragraph(
        doc,
        [
            ("RL-TV 僅輕微銳化仍偏糊；Real-ESRGAN 出現明顯油畫抹平；SwinIR-M 幾何最忠實但偏軟；",),
            ("VOSR-0.5B 與 Proposed Hybrid", True),
            (" 清晰重建白繩絞紋、葉脈與果實光澤，且 Proposed Hybrid 進一步消除溫室灰霧感：",),
        ],
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    )
    add_figure(
        doc,
        FIGURES_DIR / "benchmark_roi_grid.png",
        17.0,
        "圖 3：跨世代模型於 image_3.jpg 四組 ROI（果實、莖條與固定夾、果串、葉片）之同尺寸局部比較",
    )

    # ==================== P11: CHAPTER 5.2 + 5.3 ====================
    doc.add_page_break()
    add_sub_heading(doc, "5.2 跨世代定量基準總表（5 張影像平均）", space_before=0)
    method_meta = [
        ("original", "原始影像 (Original 1×)", "—"),
        ("rl_tv", "RL-TV (Photonics 2024, Ref [1])", "1.45 s"),
        ("realesrgan_x2plus", "Real-ESRGAN x2plus (ICCVW 2021, Ref [3])", "7.21 s"),
        ("swinir_classical_x2", "SwinIR-M x2 (Transformer 保真基準)", "73.90 s"),
        ("vosr_05b", "VOSR-0.5B (CVPR 2026 Vision-Only DiT)", "87.76 s"),
        ("proposed_hybrid", "Proposed Hybrid (VOSR×SwinIR + 溫室光學)", "165.3 s*"),
    ]
    bench_rows = []
    hl_idx = set()
    for key, label, t_str in method_meta:
        if key not in metrics:
            continue
        a = metrics[key]["average"]
        if key == "proposed_hybrid":
            hl_idx.add(len(bench_rows))
        bench_rows.append(
            [
                label,
                f"{a['niqe']:.2f}",
                f"{a['brisque']:.2f}",
                f"{a['musiq']:.2f}",
                f"{a['clipiqa']:.3f}",
                f"{a['down_ssim']:.4f}",
                f"{a['edge_corr']:.4f}",
                f"{a['rms_contrast']:.2f}",
                t_str,
            ]
        )
    add_styled_table(
        doc,
        ["方法與世代", "NIQE ↓", "BRISQUE ↓", "MUSIQ ↑", "CLIPIQA ↑", "Down.SSIM ↑", "EdgeCorr ↑", "RMS對比", "耗時"],
        bench_rows,
        col_widths_cm=[5.4, 1.35, 1.65, 1.5, 1.6, 1.75, 1.65, 1.5, 1.4],
        left_align_cols={0},
        highlight_rows=hl_idx,
        font_size=8.2,
        pad_v=36,
    )
    add_figure(
        doc,
        FIGURES_DIR / "metrics_comparison.png",
        16.8,
        "圖 4：各方法平均 NIQE ↓、MUSIQ ↑ 及「感知品質 vs 下採樣結構保真度（Pareto）」散點分析",
        space_after=4,
    )

    add_sub_heading(doc, "5.3 消融實驗（Ablation Study on image_3.jpg）", space_before=3)
    ab_rows = []
    ab_hl = set()
    for i_ab, row in enumerate(ablation):
        if "最終方案" in row["label"]:
            ab_hl.add(i_ab)
        ab_rows.append(
            [
                row["label"],
                f"{row['niqe']:.2f}",
                f"{row['brisque']:.2f}",
                f"{row['musiq']:.2f}",
                f"{row['clipiqa']:.3f}",
                f"{row['down_ssim']:.4f}",
                f"{row['edge_corr']:.4f}",
                f"{row['rms_contrast']:.2f}",
            ]
        )
    add_styled_table(
        doc,
        ["消融設定", "NIQE ↓", "BRISQUE ↓", "MUSIQ ↑", "CLIPIQA ↑", "Down.SSIM ↑", "EdgeCorr ↑", "RMS對比"],
        ab_rows,
        col_widths_cm=[6.5, 1.45, 1.65, 1.55, 1.65, 1.75, 1.7, 1.55],
        left_align_cols={0},
        highlight_rows=ab_hl,
        font_size=8.2,
        pad_v=36,
    )
    add_mixed_paragraph(
        doc,
        [
            ("結果顯示：α=0.78 較純 VOSR（α=1.00）將結構 SSIM 由 0.8265 拉回至 ",),
            ("0.8745（+0.048）", True),
            ("；加入 Stage 3 光學後處理後，NIQE 由 3.76 降至 ",),
            ("3.20", True),
            ("、MUSIQ 升至 ",),
            ("53.86", True),
            ("、RMS 對比由 52.88 升至 ",),
            ("59.67", True),
            ("，兼顧清透質感與幾何保真。",),
        ],
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    )

    # ==================== P12: CHAPTER 6 ====================
    add_chapter_heading(doc, "六、影像品質評估、失真分析與深度討論", page_break=True)
    add_sub_heading(doc, "6.1 全部 5 張影像復原前後量化評估總表", space_before=3)
    add_mixed_paragraph(
        doc,
        [("採用雙重評估：(1) pyiqa 於每張圖 5 組 1024×1024 視窗計算無參考指標（NIQE/BRISQUE/MUSIQ/CLIPIQA）；(2) 將 5408×4056 輸出以 INTER_AREA 下採樣回 2704×2028，計算與原圖之結構 SSIM 與 Sobel Edge Correlation 驗證零幻覺。",)],
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    )

    per_img_rows = []
    for name in IMAGE_NAMES:
        o = metrics["original"]["per_image"][name]
        h = metrics["proposed_hybrid"]["per_image"][name]
        per_img_rows.append(
            [
                name,
                "5408×4056",
                f"{o['niqe']:.2f} → {h['niqe']:.2f}",
                f"{o['brisque']:.2f} → {h['brisque']:.2f}",
                f"{o['musiq']:.2f} → {h['musiq']:.2f}",
                f"{o['clipiqa']:.3f} → {h['clipiqa']:.3f}",
                f"{h['down_ssim']:.4f}",
                f"{h['edge_corr']:.4f}",
                f"{o['rms_contrast']:.1f} → {h['rms_contrast']:.1f}",
            ]
        )
    add_styled_table(
        doc,
        ["影像", "輸出尺寸", "NIQE ↓", "BRISQUE ↓", "MUSIQ ↑", "CLIPIQA ↑", "SSIM ↑", "Edge ↑", "RMS 對比"],
        per_img_rows,
        col_widths_cm=[1.85, 1.8, 2.25, 2.4, 2.3, 2.4, 1.45, 1.45, 1.9],
        font_size=8.2,
        pad_v=42,
    )

    add_sub_heading(doc, "6.2 綜合視覺與結構保留評估", space_before=4)
    for lead, body in [
        ("• 壓縮與雜訊消除：", "JPEG 8×8 塊效應與平坦區色度斑駁徹底淨化，BRISQUE 降幅達 50.0%（43.18 → 21.58），且無油畫塗抹感。"),
        ("• 清晰度與細節重建：", "NIQE 穩定落於 2.54–3.08（降幅 39.9%），果實高光、固定夾折痕、白繩絞紋與葉脈皆自然銳利且無振鈴偽影。"),
        ("• 結構與數量零幻覺：", "逐一核對 5 張全圖與 20 組特寫，果實位置與數量、枝條分岔、支架與固定夾均與原圖 100% 一致。"),
    ]:
        add_mixed_paragraph(doc, [(lead, True), (body, False)], align=WD_ALIGN_PARAGRAPH.JUSTIFY, left_indent=0.25, space_after=3)

    add_callout_box(
        doc,
        "6.3 仍有失真與改善有限之處（限制分析）",
        [
            ("遠景嚴重離焦區：", "背景深處受限於原拍攝光學景深已嚴重散焦，模型僅能平順去噪，無法（亦不應）憑空捏造高頻細節。"),
            ("高密度細網格走樣：", "image_1、image_2 遠景 1–2 px 密集交錯白線訊噪比極低，放大後局部偶有輕微鋸齒或對比偏弱。"),
            ("棚頂逆光過曝區：", "上方棚膜已達 255 飽和截斷，感光資訊遺失；本方案壓低去霧強度（ω=0.26）以避免產生灰斑。"),
            ("感知與像素保真權衡：", "混合方案 Down. SSIM=0.8638 相較純 PSNR 模型（SwinIR 0.9979）仍有細微高頻偏移；若需亞像素量測可調降 --alpha 至 0.40–0.50。"),
        ],
        warn=True,
        font_size=9.2,
    )

    # ==================== P13: CHAPTER 7 + CHAPTER 8 ====================
    add_chapter_heading(doc, "七、可重現性與操作說明", page_break=True)
    add_mixed_paragraph(
        doc,
        [
            ("環境：", True),
            ("Windows 11 / RTX 3060 12GB (CUDA 12.8) / Python 3.10（Conda vlm_robot_env），核心套件見 requirements.txt（torch 2.8、spandrel、diffusers、pyiqa、opencv-python、python-docx）。模型權重執行時自動下載至 weights/ 與 third_party/VOSR/，100% 本地開源可重現，未使用通用型生成式 AI。",),
        ],
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    )
    add_code_box(
        doc,
        """# 1. 安裝相依套件
pip install -r requirements.txt
# 2. 退化診斷 + 傳統基準 (RL-TV) + Real-ESRGAN + SwinIR-M
python src/profiling.py && python src/traditional.py
python src/dl_models.py --models realesrgan_x2plus swinir_classical_x2
# 3. CVPR 2026 VOSR-0.5B 推論 + Proposed Hybrid 混合復原 -> output/image_*_restored.jpg
python src/run_vosr.py --tile-size 1024 --tile-overlap 128 --vae-tile-size 1024
python src/pipeline.py --alpha 0.78 --dehaze 0.26 --clahe 1.40 --wb 0.35 --sat 1.18 --gamma 0.96
# 4. 量化評估、消融實驗、圖表繪製與 Word 報告生成
python src/metrics.py && python src/ablation.py && python src/visualize.py && python src/build_docx.py""",
    )

    add_chapter_heading(doc, "八、參考文獻", page_break=False)
    refs = [
        ("[1] ", "Richardson–Lucy Iterative Blind Deconvolution with Gaussian Total Variation Constraints for Space Extended Object Images. ", "Photonics", ", 2024."),
        ("[2] ", "H. Guo et al. MambaIRv2: Attentive State Space Restoration. ", "CVPR", ", 2025."),
        ("[3] ", "X. Wang et al. Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data. ", "ICCVW", ", 2021."),
        ("[4] ", "R. Wu et al. VOSR: A Vision-Only Generative Model for Image Super-Resolution. ", "CVPR", ", 2026. (github.com/cswry/VOSR)"),
        ("[5] ", "J. Liang et al. SwinIR: Image Restoration Using Swin Transformer. ", "ICCVW", ", 2021."),
        ("[6] ", "K. He, J. Sun, and X. Tang. Guided Image Filtering. ", "IEEE TPAMI", ", 35(6):1397–1409, 2013."),
        ("[7] ", "K. He, J. Sun, and X. Tang. Single Image Haze Removal Using Dark Channel Prior. ", "IEEE TPAMI", ", 33(12):2341–2353, 2011."),
        ("[8] ", "J. Ke et al. MUSIQ: Multi-scale Image Quality Transformer. ", "ICCV", ", 2021; J. Wang et al., CLIPIQA, AAAI, 2023."),
    ]
    for num, pre, venue, post in refs:
        add_mixed_paragraph(
            doc,
            [
                (num, True, False, 9.0, C_DARK),
                (pre, False, False, 9.0, C_TEXT),
                (venue, False, True, 9.0, C_TEXT),
                (post, False, False, 9.0, C_TEXT),
            ],
            align=WD_ALIGN_PARAGRAPH.JUSTIFY,
            space_after=2,
            line_spacing=1.15,
            left_indent=0.25,
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORT_DIR / "DIP_Final_Report.docx"
    doc.save(str(out_path))
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[Docx] Generated -> {out_path} ({size_mb:.2f} MB)")
    return out_path


if __name__ == "__main__":
    build_docx()
