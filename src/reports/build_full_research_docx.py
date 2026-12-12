#!/usr/bin/env python
"""Shared DOCX builder for the OV-GeoAI-v3 Full Research Report (EN + TH).

Usage
-----
python build_full_research_docx.py --content content_EN.md \
       --refs verified_references.json --out Report_EN.docx [--strict]

The builder renders exactly the markup defined in
``reports/full_research/CONVENTIONS.md`` section 4:

* front-matter block (``---`` ... ``---``) with title, subtitle, authors,
  affiliation, date, language (en|th) and optional running_head / report_type
* ``#``..``####`` headings, blank-line separated justified paragraphs,
  inline ``*italic*``, ``**bold**``, ``***bold-italic***``, ```code```,
  ``<sup>..</sup>`` and ``<sub>..</sub>``
* Vancouver citations ``[@key]`` / ``[@k1; @k2]`` -> ``[1]``, ``[2-4]``
  numbered by first appearance (per document)
* ``[[FIG: path.png | caption]]`` auto-numbered figures (6.3 in width)
* ``[[TABLE: path.csv | caption | col1,col2 | maxrows]]`` CSV tables
* GitHub pipe tables (optionally preceded by a line ``Table: caption``
  which makes them numbered tables)
* ``$$ ... $$`` numbered display equations
* ``- item`` / ``1. item`` list paragraphs
* ``[[TOC]]``, ``[[LIST_OF_FIGURES]]``, ``[[LIST_OF_TABLES]]``,
  ``[[PAGEBREAK]]``, ``[[TITLEPAGE]]``, ``[[REFERENCES]]``
* optional cross-reference labels: put ``{#fig:id}`` / ``{#tab:id}`` /
  ``{#eq:id}`` at the end of a caption/equation and write ``{@fig:id}`` in
  the text to get the auto number.
* HTML comments ``<!-- ... -->`` are ignored.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]

NAVY = "1F3864"
TEAL = "1F6F78"
GREY = "595959"
HEADER_FILL = "1F3864"
BAND_FILL = "EAF1F8"
BORDER = "8EA9C1"

LABELS = {
    "en": {
        "figure": "Figure", "table": "Table", "toc": "Contents",
        "lof": "List of Figures", "lot": "List of Tables",
        "refs": "References", "report_type": "Full Research Report",
        "fig_sep": ". ", "tab_sep": ". ", "update": "Right-click and choose "
        "Update Field (or press F9) to refresh this list.",
    },
    "th": {
        "figure": "ภาพที่", "table": "ตารางที่", "toc": "สารบัญ",
        "lof": "สารบัญภาพ", "lot": "สารบัญตาราง",
        "refs": "เอกสารอ้างอิง", "report_type": "รายงานการวิจัยฉบับสมบูรณ์",
        "fig_sep": " ", "tab_sep": " ", "update": "คลิกขวาแล้วเลือก Update Field "
        "(หรือกด F9) เพื่อปรับปรุงรายการนี้",
    },
}

TYPO = {
    "en": dict(body_font="Cambria", head_font="Calibri", body=11, h1=18, h2=14,
               h3=12, h4=11, caption=9.5, table=9, ref=10, title=24,
               subtitle=14, line=1.15, header=8.5, eq=11),
    "th": dict(body_font="TH Sarabun New", head_font="TH Sarabun New", body=16,
               h1=22, h2=18, h3=16, h4=16, caption=14, table=12, ref=14,
               title=28, subtitle=18, line=1.0, header=12, eq=15),
}

CITE_RE = re.compile(r"\[@([^\]]+)\]")
XREF_DEF_RE = re.compile(r"\s*\{#((?:fig|tab|eq):[A-Za-z0-9_\-]+)\}\s*$")
XREF_USE_RE = re.compile(r"\{@((?:fig|tab|eq):[A-Za-z0-9_\-]+)\}")
INLINE_RE = re.compile(
    r"(\*\*\*(?P<bi>.+?)\*\*\*|\*\*(?P<b>.+?)\*\*|\*(?P<i>[^\s*](?:[^*]*[^\s*])?)\*"
    r"|`(?P<c>[^`]+)`|<sup>(?P<sup>.+?)</sup>|<sub>(?P<sub>.+?)</sub>)")
THAI_RE = re.compile(r"[\u0E00-\u0E7F]")


# --------------------------------------------------------------------------
# low-level XML helpers
# --------------------------------------------------------------------------
def _rpr(run_or_style_el):
    return run_or_style_el.get_or_add_rPr()


def set_rfonts(rpr, latin: str, cs: str | None = None, east: str | None = None):
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for att in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rfonts.get(qn(att)) is not None:
            del rfonts.attrib[qn(att)]
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), east or cs or latin)
    rfonts.set(qn("w:cs"), cs or latin)


def _set_onoff(rpr, tag, val: bool | None):
    if val is None:
        return
    el = rpr.find(qn(tag))
    if el is None:
        el = OxmlElement(tag)
        rpr.append(el)
    el.set(qn("w:val"), "1" if val else "0")


def set_size(rpr, pt: float):
    half = str(int(round(pt * 2)))
    for tag in ("w:sz", "w:szCs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = OxmlElement(tag)
            rpr.append(el)
        el.set(qn("w:val"), half)


def set_color(rpr, hexcolor: str):
    el = rpr.find(qn("w:color"))
    if el is None:
        el = OxmlElement("w:color")
        rpr.append(el)
    for att in ("w:themeColor", "w:themeShade", "w:themeTint"):
        if el.get(qn(att)) is not None:
            del el.attrib[qn(att)]
    el.set(qn("w:val"), hexcolor)


def set_lang(rpr, lang: str):
    el = rpr.find(qn("w:lang"))
    if el is None:
        el = OxmlElement("w:lang")
        rpr.append(el)
    el.set(qn("w:val"), "th-TH" if lang == "th" else "en-US")
    if lang == "th":
        el.set(qn("w:eastAsia"), "th-TH")
        el.set(qn("w:bidi"), "th-TH")


def shade(cell, fill: str):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def add_field(paragraph, instr: str, result: str = "", fmt=None):
    """Insert a complex field (begin/instr/separate/result/end) in paragraph."""
    def mk(tag, **att):
        el = OxmlElement(tag)
        for k, v in att.items():
            el.set(qn(k), v)
        return el

    r1 = paragraph.add_run()
    r1._r.append(mk("w:fldChar", **{"w:fldCharType": "begin"}))
    r2 = paragraph.add_run()
    it = mk("w:instrText", **{"xml:space": "preserve"})
    it.text = f" {instr} "
    r2._r.append(it)
    r3 = paragraph.add_run()
    r3._r.append(mk("w:fldChar", **{"w:fldCharType": "separate"}))
    r4 = paragraph.add_run(result)
    r5 = paragraph.add_run()
    r5._r.append(mk("w:fldChar", **{"w:fldCharType": "end"}))
    runs = [r1, r2, r3, r4, r5]
    if fmt:
        for r in runs:
            fmt(r)
    return r4


def fld_char(run, typ):
    el = OxmlElement("w:fldChar")
    el.set(qn("w:fldCharType"), typ)
    run._r.append(el)


def instr_text(run, text):
    el = OxmlElement("w:instrText")
    el.set(qn("xml:space"), "preserve")
    el.text = f" {text} "
    run._r.append(el)


# --------------------------------------------------------------------------
# content parsing
# --------------------------------------------------------------------------
def parse_front_matter(text: str):
    meta = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i < len(lines) and lines[i].strip() == "---":
        j = i + 1
        while j < len(lines) and lines[j].strip() != "---":
            ln = lines[j]
            if ":" in ln:
                k, v = ln.split(":", 1)
                v = v.strip()
                v = re.sub(r"\s+\(.*\)$", "", v) if k.strip() == "language" else v
                if v.startswith("[") and v.endswith("]"):
                    v = v[1:-1].strip()
                meta[k.strip().lower()] = v.strip().strip('"').strip("'")
            j += 1
        body = "\n".join(lines[j + 1:])
    else:
        body = text
    meta["language"] = (meta.get("language") or "en").split()[0].lower()
    if meta["language"] not in LABELS:
        meta["language"] = "en"
    return meta, body


def parse_blocks(body: str):
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    lines = body.splitlines()
    blocks = []
    para: list[str] = []

    def flush():
        if para:
            blocks.append({"type": "para", "text": " ".join(s.strip() for s in para)})
            para.clear()

    i = 0
    pending_table_caption = None
    while i < len(lines):
        raw = lines[i]
        ln = raw.strip()
        if not ln:
            flush()
            i += 1
            continue
        if re.match(r"^[-*_]{3,}$", ln):
            flush()
            i += 1
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", ln)
        if m:
            flush()
            blocks.append({"type": "heading", "level": len(m.group(1)), "text": m.group(2).strip()})
            i += 1
            continue
        m = re.match(r"^\[\[(TOC|PAGEBREAK|TITLEPAGE|REFERENCES|LIST_OF_FIGURES|LIST_OF_TABLES)\]\]$", ln)
        if m:
            flush()
            blocks.append({"type": m.group(1).lower()})
            i += 1
            continue
        m = re.match(r"^\[\[FIG:\s*(.+?)\]\]$", ln)
        if m:
            flush()
            parts = [p.strip() for p in m.group(1).split("|", 1)]
            blocks.append({"type": "fig", "path": parts[0], "caption": parts[1] if len(parts) > 1 else ""})
            i += 1
            continue
        m = re.match(r"^\[\[TABLE:\s*(.+?)\]\]$", ln)
        if m:
            flush()
            parts = [p.strip() for p in m.group(1).split("|")]
            cols = [c.strip() for c in parts[2].split(",") if c.strip()] if len(parts) > 2 and parts[2] else None
            maxrows = int(parts[3]) if len(parts) > 3 and parts[3].strip().isdigit() else None
            blocks.append({"type": "csvtable", "path": parts[0], "caption": parts[1] if len(parts) > 1 else "",
                           "cols": cols, "maxrows": maxrows})
            i += 1
            continue
        if ln.startswith("$$"):
            flush()
            if ln.endswith("$$") and len(ln) > 4:
                eq = ln[2:-2].strip()
                i += 1
            else:
                buf = [ln[2:]]
                i += 1
                while i < len(lines) and "$$" not in lines[i]:
                    buf.append(lines[i].strip())
                    i += 1
                if i < len(lines):
                    buf.append(lines[i].split("$$")[0])
                    i += 1
                eq = " ".join(b.strip() for b in buf if b.strip())
            blocks.append({"type": "eq", "text": eq})
            continue
        m = re.match(r"^Table:\s+(.+)$", ln)
        if m and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            flush()
            pending_table_caption = m.group(1).strip()
            i += 1
            continue
        if ln.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                r = lines[i].strip()
                if re.match(r"^\|?\s*:?-{2,}", r.replace("|", "|").strip("| ")) and set(r.replace(" ", "")) <= set("|-:"):
                    i += 1
                    continue
                cells = [c.strip() for c in r.strip().strip("|").split("|")]
                rows.append(cells)
                i += 1
            blocks.append({"type": "pipetable", "rows": rows, "caption": pending_table_caption})
            pending_table_caption = None
            continue
        m = re.match(r"^([-*+])\s+(.*)$", ln)
        if m:
            flush()
            blocks.append({"type": "bullet", "text": m.group(2)})
            i += 1
            continue
        m = re.match(r"^(\d{1,2}[.)])\s+(.*)$", ln)
        if m:
            flush()
            blocks.append({"type": "numbered", "num": m.group(1), "text": m.group(2)})
            i += 1
            continue
        para.append(ln)
        i += 1
    flush()
    return blocks


def compress(nums: list[int]) -> str:
    nums = sorted(set(nums))
    out = []
    i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        if j - i >= 2:
            out.append(f"{nums[i]}\u2013{nums[j]}")
        else:
            out.extend(str(n) for n in nums[i:j + 1])
        i = j + 1
    return "[" + ",".join(out) + "]"


def split_keys(s: str):
    return [k.strip().lstrip("@").strip() for k in re.split(r"[;,]", s) if k.strip().lstrip("@").strip()]


# --------------------------------------------------------------------------
# Vancouver formatting
# --------------------------------------------------------------------------
def vancouver(ref: dict) -> tuple[str, str | None]:
    authors = [a for a in (ref.get("authors") or []) if a]
    if len(authors) > 6:
        auth = ", ".join(authors[:6]) + ", et al."
    else:
        auth = ", ".join(authors)
        if auth:
            auth += "."
    title = (ref.get("title") or "").strip().rstrip(".")
    if title and title[-1] not in "?!":
        title += "."
    journal = (ref.get("journal") or "").strip().rstrip(".")
    if not journal and ref.get("arxiv"):
        journal = "arXiv [Preprint]"
    year = str(ref.get("year") or "").strip()
    vol = str(ref.get("volume") or "").strip()
    iss = str(ref.get("issue") or "").strip()
    pages = str(ref.get("pages") or "").strip()
    src = year
    if vol:
        src += f";{vol}"
    if iss:
        src += f"({iss})"
    if pages:
        src += f":{pages}"
    parts = [p for p in (auth, title) if p]
    if journal:
        parts.append(journal + ".")
    if src:
        parts.append(src + ".")
    txt = " ".join(parts)
    doi = (ref.get("doi") or "").strip()
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi, flags=re.I)
    tail = []
    if ref.get("pmid"):
        tail.append(f"PMID: {ref['pmid']}.")
    if ref.get("arxiv") and not doi:
        tail.append(f"arXiv:{ref['arxiv']}.")
    if not doi and not ref.get("pmid") and not ref.get("arxiv"):
        if ref.get("openalex_id"):
            tail.append(f"OpenAlex: {ref['openalex_id']}.")
        elif ref.get("url"):
            tail.append(f"Available from: {ref['url']}.")
    return txt, doi or None, " ".join(tail)


# --------------------------------------------------------------------------
# builder
# --------------------------------------------------------------------------
class Builder:
    def __init__(self, meta, blocks, refs, content_dir: Path):
        self.meta = meta
        self.lang = meta["language"]
        self.L = LABELS[self.lang]
        self.T = TYPO[self.lang]
        self.blocks = blocks
        self.refs = {r["key"]: r for r in refs}
        self.content_dir = content_dir
        self.doc = Document()
        self.warnings: list[str] = []
        self.cite_order: list[str] = []
        self.cite_num: dict[str, int] = {}
        self.xref: dict[str, int] = {}
        self.fig_n = self.tab_n = self.eq_n = 0
        self.figures: list[str] = []
        self.tables: list[str] = []
        self.headings: list[tuple[int, str]] = []
        self.pending_break = False
        self.n_images = 0
        self.n_tables = 0
        self.words = 0
        self._prescan()
        self._setup_document()

    # ---------------- prescan: citation order, numbering, xrefs ----------
    def _prescan(self):
        fig = tab = eq = 0

        def cites(text):
            for m in CITE_RE.finditer(text or ""):
                for k in split_keys(m.group(1)):
                    if k not in self.cite_num:
                        self.cite_num[k] = len(self.cite_order) + 1
                        self.cite_order.append(k)

        for b in self.blocks:
            t = b["type"]
            if t == "fig":
                fig += 1
                m = XREF_DEF_RE.search(b["caption"])
                if m:
                    self.xref[m.group(1)] = fig
                    b["caption"] = XREF_DEF_RE.sub("", b["caption"])
                self.figures.append(b["caption"])
                cites(b["caption"])
            elif t in ("csvtable",) or (t == "pipetable" and b.get("caption")):
                tab += 1
                m = XREF_DEF_RE.search(b["caption"])
                if m:
                    self.xref[m.group(1)] = tab
                    b["caption"] = XREF_DEF_RE.sub("", b["caption"])
                self.tables.append(b["caption"])
                cites(b["caption"])
                if t == "pipetable":
                    for row in b["rows"]:
                        for c in row:
                            cites(c)
            elif t == "pipetable":
                for row in b["rows"]:
                    for c in row:
                        cites(c)
            elif t == "eq":
                eq += 1
                m = XREF_DEF_RE.search(b["text"])
                if m:
                    self.xref[m.group(1)] = eq
                    b["text"] = XREF_DEF_RE.sub("", b["text"])
            elif t == "heading":
                self.headings.append((b["level"], b["text"]))
                cites(b["text"])
            elif "text" in b:
                cites(b["text"])
        for k in self.cite_order:
            if k not in self.refs:
                self.warnings.append(f"citation key not in verified_references.json: {k}")

    # ---------------- document styles ------------------------------------
    def _setup_document(self):
        d = self.doc
        T = self.T
        sec = d.sections[0]
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(2.5)
        sec.top_margin = sec.bottom_margin = Cm(2.54)
        sec.header_distance = sec.footer_distance = Cm(1.25)
        self.content_width = sec.page_width - sec.left_margin - sec.right_margin

        styles = d.styles
        normal = styles["Normal"]
        self._style_font(normal, T["body_font"], T["body"])
        pf = normal.paragraph_format
        pf.line_spacing = T["line"]
        pf.space_after = Pt(6 if self.lang == "en" else 4)

        heads = {1: (T["h1"], NAVY, False), 2: (T["h2"], NAVY, False),
                 3: (T["h3"], TEAL, False), 4: (T["h4"], TEAL, True)}
        for lvl, (size, color, ital) in heads.items():
            st = styles[f"Heading {lvl}"]
            self._style_font(st, T["head_font"], size, bold=True, italic=ital, color=color)
            st.paragraph_format.keep_with_next = True
            st.paragraph_format.space_before = Pt({1: 0, 2: 14, 3: 10, 4: 8}[lvl])
            st.paragraph_format.space_after = Pt({1: 12, 2: 6, 3: 4, 4: 3}[lvl])
            st.paragraph_format.line_spacing = 1.0
            if lvl == 1:
                st.paragraph_format.page_break_before = True
        cap = styles["Caption"]
        self._style_font(cap, T["body_font"], T["caption"], bold=False, italic=False, color="262626")
        cap.paragraph_format.space_before = Pt(3)
        cap.paragraph_format.space_after = Pt(10)
        cap.paragraph_format.line_spacing = 1.0
        for name in ("Header", "Footer"):
            self._style_font(styles[name], T["head_font"] if self.lang == "en" else T["body_font"],
                             T["header"], color=GREY)
        # TOC styles
        for lvl in (1, 2, 3):
            try:
                st = styles[f"toc {lvl}"]
            except KeyError:
                st = styles.add_style(f"toc {lvl}", WD_STYLE_TYPE.PARAGRAPH)
                st.base_style = normal
            self._style_font(st, T["body_font"], T["body"] - (0 if lvl == 1 else 0.5), bold=(lvl == 1))
            st.paragraph_format.left_indent = Cm(0.6 * (lvl - 1))
            st.paragraph_format.space_after = Pt(2)
        try:
            tof = styles["table of figures"]
        except KeyError:
            tof = styles.add_style("table of figures", WD_STYLE_TYPE.PARAGRAPH)
            tof.base_style = normal
        self._style_font(tof, T["body_font"], T["body"] - 0.5)
        tof.paragraph_format.space_after = Pt(2)
        tof.paragraph_format.left_indent = Cm(0)

        # update fields on open (TOC / LOF / LOT / SEQ / PAGE)
        settings = d.settings.element
        uf = OxmlElement("w:updateFields")
        uf.set(qn("w:val"), "true")
        settings.append(uf)
        # theme-independent default language
        cp = d.core_properties
        cp.title = self.meta.get("title", "")
        cp.subject = self.meta.get("subtitle", "")
        cp.author = self.meta.get("authors", "")
        cp.language = "th-TH" if self.lang == "th" else "en-US"
        cp.keywords = "Opisthorchis viverrini; Bithynia; GeoAI; CMIP6; Thailand"

        # header / footer
        sec.different_first_page_header_footer = True
        hp = sec.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        rh = self.meta.get("running_head") or self.meta.get("title", "")
        if len(rh) > 90:
            rh = rh[:87].rsplit(" ", 1)[0] + "…"
        r = hp.add_run(rh)
        self.fmt(r, size=T["header"], italic=True, color=GREY)
        self._bottom_border(hp)
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if self.lang == "th":
            self.fmt(fp.add_run("หน้า "), size=T["header"], color=GREY)
        add_field(fp, "PAGE", "1", fmt=lambda rr: self.fmt(rr, size=T["header"], color=GREY))

    def _bottom_border(self, p):
        ppr = p._p.get_or_add_pPr()
        bdr = OxmlElement("w:pBdr")
        b = OxmlElement("w:bottom")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "4")
        b.set(qn("w:space"), "1")
        b.set(qn("w:color"), BORDER)
        bdr.append(b)
        ppr.append(bdr)

    def _style_font(self, style, font, size, bold=None, italic=None, color=None):
        rpr = style.element.get_or_add_rPr()
        set_rfonts(rpr, font, cs=font if self.lang == "en" else "TH Sarabun New",
                   east=font if self.lang == "en" else "TH Sarabun New")
        set_size(rpr, size)
        _set_onoff(rpr, "w:b", bold)
        _set_onoff(rpr, "w:bCs", bold)
        _set_onoff(rpr, "w:i", italic)
        _set_onoff(rpr, "w:iCs", italic)
        if color:
            set_color(rpr, color)
        set_lang(rpr, self.lang)

    # ---------------- run formatting -------------------------------------
    def fmt(self, run, bold=None, italic=None, size=None, color=None, font=None,
            sup=False, sub=False, code=False):
        rpr = run._r.get_or_add_rPr()
        f = font or self.T["body_font"]
        if code:
            f = "Consolas"
        cs = "TH Sarabun New" if (self.lang == "th" or THAI_RE.search(run.text or "")) else f
        set_rfonts(rpr, f, cs=cs, east=cs)
        if bold is not None:
            _set_onoff(rpr, "w:b", bold)
            _set_onoff(rpr, "w:bCs", bold)
        if italic is not None:
            _set_onoff(rpr, "w:i", italic)
            _set_onoff(rpr, "w:iCs", italic)
        if color:
            set_color(rpr, color)
        if size:
            set_size(rpr, size)
        if sup or sub:
            va = OxmlElement("w:vertAlign")
            va.set(qn("w:val"), "superscript" if sup else "subscript")
            rpr.append(va)
        set_lang(rpr, self.lang)
        return run

    def resolve_text(self, text: str) -> str:
        def rep_cite(m):
            nums = []
            for k in split_keys(m.group(1)):
                if k in self.cite_num:
                    nums.append(self.cite_num[k])
            return compress(nums) if nums else "[?]"

        text = CITE_RE.sub(rep_cite, text)

        def rep_x(m):
            key = m.group(1)
            if key in self.xref:
                return str(self.xref[key])
            self.warnings.append(f"unresolved cross-reference {{@{key}}}")
            return "??"

        return XREF_USE_RE.sub(rep_x, text)

    def add_inline(self, p, text, size=None, bold=None, italic=None, color=None, font=None,
                   count=True):
        text = self.resolve_text(text)
        if count:
            self._count(text)
        pos = 0
        for m in INLINE_RE.finditer(text):
            if m.start() > pos:
                self.fmt(p.add_run(text[pos:m.start()]), bold=bold, italic=italic, size=size,
                         color=color, font=font)
            g = m.groupdict()
            if g["bi"] is not None:
                self._nested(p, g["bi"], size, True, True, color, font)
            elif g["b"] is not None:
                self._nested(p, g["b"], size, True, italic, color, font)
            elif g["i"] is not None:
                self._nested(p, g["i"], size, bold, not bool(italic), color, font)
            elif g["c"] is not None:
                self.fmt(p.add_run(g["c"]), size=(size or self.T["body"]) - 1, code=True, color=color)
            elif g["sup"] is not None:
                self.fmt(p.add_run(g["sup"]), bold=bold, italic=italic, size=size, color=color,
                         font=font, sup=True)
            elif g["sub"] is not None:
                self.fmt(p.add_run(g["sub"]), bold=bold, italic=italic, size=size, color=color,
                         font=font, sub=True)
            pos = m.end()
        if pos < len(text):
            self.fmt(p.add_run(text[pos:]), bold=bold, italic=italic, size=size, color=color, font=font)

    def _nested(self, p, text, size, bold, italic, color, font):
        # one more level of inline parsing inside bold/italic spans
        pos = 0
        for m in INLINE_RE.finditer(text):
            if m.start() > pos:
                self.fmt(p.add_run(text[pos:m.start()]), bold=bold, italic=italic, size=size,
                         color=color, font=font)
            g = m.groupdict()
            inner = g["bi"] or g["b"] or g["i"] or g["c"] or g["sup"] or g["sub"] or ""
            b2 = True if (g["b"] is not None or g["bi"] is not None) else bold
            i2 = (not bool(italic)) if g["i"] is not None else (True if g["bi"] is not None else italic)
            self.fmt(p.add_run(inner), bold=b2, italic=i2, size=size, color=color, font=font,
                     sup=g["sup"] is not None, sub=g["sub"] is not None, code=g["c"] is not None)
            pos = m.end()
        if pos < len(text):
            self.fmt(p.add_run(text[pos:]), bold=bold, italic=italic, size=size, color=color, font=font)

    def _count(self, text):
        plain = re.sub(r"[*`]", "", text)
        if self.lang == "th":
            # approximate: Latin words + Thai chars/5.5 (mean Thai word length)
            thai = len(THAI_RE.findall(plain))
            latin = len(re.findall(r"[A-Za-z0-9]+", plain))
            self.words += latin + int(thai / 5.5)
        else:
            self.words += len(plain.split())

    # ---------------- paragraph helpers ----------------------------------
    def new_par(self, style=None):
        p = self.doc.add_paragraph(style=style)
        if self.pending_break:
            p.paragraph_format.page_break_before = True
            self.pending_break = False
        return p

    def body_align(self):
        # plain 'both' justification for Thai too: 'thaiDistribute' letter-spaces
        # short lines badly when Thai word-breaking is unavailable.
        return WD_ALIGN_PARAGRAPH.JUSTIFY

    # ---------------- renderers ------------------------------------------
    def render(self):
        prev = None
        for idx, b in enumerate(self.blocks):
            t = b["type"]
            getattr(self, f"r_{t}")(b, prev)
            prev = t
        return self.doc

    def r_heading(self, b, prev):
        lvl = b["level"]
        p = self.doc.add_paragraph(style=f"Heading {lvl}")
        if lvl == 1:
            self.pending_break = False
        elif self.pending_break:
            p.paragraph_format.page_break_before = True
            self.pending_break = False
        r_bold = True if lvl <= 4 else None
        r_ital = True if lvl == 4 else None
        self.add_inline(p, b["text"], bold=r_bold, italic=r_ital, count=True)

    def r_para(self, b, prev):
        p = self.new_par()
        p.alignment = self.body_align()
        self.add_inline(p, b["text"])

    def r_bullet(self, b, prev):
        p = self.new_par()
        p.alignment = self.body_align()
        pf = p.paragraph_format
        pf.left_indent = Cm(0.9)
        pf.first_line_indent = Cm(-0.5)
        pf.space_after = Pt(3)
        self.fmt(p.add_run("•\t"))
        pf.tab_stops.add_tab_stop(Cm(0.9))
        self.add_inline(p, b["text"])

    def r_numbered(self, b, prev):
        p = self.new_par()
        p.alignment = self.body_align()
        pf = p.paragraph_format
        pf.left_indent = Cm(0.9)
        pf.first_line_indent = Cm(-0.6)
        pf.space_after = Pt(3)
        pf.tab_stops.add_tab_stop(Cm(0.9))
        self.fmt(p.add_run(b["num"] + "\t"))
        self.add_inline(p, b["text"])

    def r_eq(self, b, prev):
        self.eq_n += 1
        p = self.new_par()
        pf = p.paragraph_format
        pf.space_before = Pt(6)
        pf.space_after = Pt(6)
        pf.keep_together = True
        w = self.content_width
        pf.tab_stops.add_tab_stop(int(w / 2), WD_TAB_ALIGNMENT.CENTER)
        pf.tab_stops.add_tab_stop(w, WD_TAB_ALIGNMENT.RIGHT)
        self.fmt(p.add_run("\t"))
        text = self.resolve_text(b["text"])
        text = re.sub(r"\s\*\s", " \u00b7 ", text)
        self._eq_runs(p, text)
        self.fmt(p.add_run(f"\t({self.eq_n})"), size=self.T["eq"])

    def _eq_runs(self, p, text):
        # support ^{...} / _{...} / ^x / _x as super/subscripts
        pat = re.compile(r"(\^\{[^}]*\}|_\{[^}]*\}|\^[A-Za-z0-9.+\-]+|_[A-Za-z0-9]+)")
        pos = 0
        font = "Cambria Math"
        for m in pat.finditer(text):
            if m.start() > pos:
                self.fmt(p.add_run(text[pos:m.start()]), italic=True, font=font, size=self.T["eq"])
            tok = m.group(0)
            sup = tok[0] == "^"
            inner = tok[2:-1] if tok[1:2] == "{" else tok[1:]
            self.fmt(p.add_run(inner), italic=True, font=font, size=self.T["eq"], sup=sup, sub=not sup)
            pos = m.end()
        if pos < len(text):
            self.fmt(p.add_run(text[pos:]), italic=True, font=font, size=self.T["eq"])

    def r_pagebreak(self, b, prev):
        self.pending_break = True

    def r_titlepage(self, b, prev):
        T, L, m = self.T, self.L, self.meta
        d = self.doc

        def line(text, size, bold=False, italic=False, color=None, before=0, after=6, font=None):
            p = d.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(before)
            p.paragraph_format.space_after = Pt(after)
            p.paragraph_format.line_spacing = 1.0
            self.add_inline(p, text, size=size, bold=bold, italic=italic, color=color, font=font,
                            count=False)
            return p

        hf = T["head_font"]
        line(m.get("affiliation", ""), T["subtitle"] - 2, bold=True, color=NAVY, before=24, after=60, font=hf)
        line((m.get("report_type") or L["report_type"]).upper() if self.lang == "en" else
             (m.get("report_type") or L["report_type"]), T["subtitle"], bold=True, color=TEAL,
             after=18, font=hf)
        p = line(m.get("title", ""), T["title"], bold=True, color=NAVY, after=14, font=hf)
        if m.get("subtitle"):
            line(m["subtitle"], T["subtitle"], italic=True, color=GREY, after=10, font=hf)
        rule = d.add_paragraph()
        self._bottom_border(rule)
        rule.paragraph_format.space_after = Pt(60)
        line(m.get("authors", ""), T["subtitle"], bold=True, after=8)
        if m.get("corresponding"):
            line(m["corresponding"], T["body"], italic=True, color=GREY, after=8)
        line(m.get("affiliation", ""), T["body"] + 1, after=4)
        if m.get("address"):
            line(m["address"], T["body"], after=4)
        line(m.get("date", ""), T["body"] + 1, color=GREY, before=40, after=4)
        if m.get("version"):
            line(m["version"], T["body"] - 1, color=GREY, after=4)
        self.pending_break = True

    def _list_title(self, text):
        p = self.new_par()
        p.paragraph_format.page_break_before = p.paragraph_format.page_break_before or False
        p.paragraph_format.space_after = Pt(12)
        p.paragraph_format.keep_with_next = True
        self.fmt(p.add_run(text), bold=True, size=self.T["h1"], color=NAVY, font=self.T["head_font"])
        return p

    def _field_list(self, instr, entries, style, title, prev):
        if prev != "heading":
            if not self.pending_break and prev is not None:
                self.pending_break = True
            self._list_title(title)
        first = self.doc.add_paragraph(style=style)
        r = first.add_run()
        fld_char(r, "begin")
        r = first.add_run()
        instr_text(r, instr)
        r = first.add_run()
        fld_char(r, "separate")
        paras = [first]
        if not entries:
            entries = [self.L["update"]]
        self.add_inline(first, entries[0], count=False)
        for e in entries[1:]:
            ep = self.doc.add_paragraph(style=style if not isinstance(e, tuple) else e[1])
            self.add_inline(ep, e if not isinstance(e, tuple) else e[0], count=False)
            paras.append(ep)
        r = paras[-1].add_run()
        fld_char(r, "end")

    def r_toc(self, b, prev):
        entries = []
        style0 = None
        for lvl, txt in self.headings:
            if lvl <= 3:
                clean = CITE_RE.sub("", txt).strip()
                entries.append((clean, f"toc {lvl}"))
        if entries:
            style0 = entries[0][1]
            first_txt = entries[0][0]
            ents = [first_txt] + entries[1:]
        else:
            ents = []
            style0 = "toc 1"
        self._field_list('TOC \\o "1-3" \\h \\z \\u', ents, style0, self.L["toc"], prev)

    def r_list_of_figures(self, b, prev):
        L = self.L
        ents = [f"{L['figure']} {i + 1}{L['fig_sep']}{CITE_RE.sub('', c).strip()}"
                for i, c in enumerate(self.figures)]
        self._field_list('TOC \\h \\z \\c "Figure"', ents, "table of figures", L["lof"], prev)

    def r_list_of_tables(self, b, prev):
        L = self.L
        ents = [f"{L['table']} {i + 1}{L['tab_sep']}{CITE_RE.sub('', c).strip()}"
                for i, c in enumerate(self.tables)]
        self._field_list('TOC \\h \\z \\c "Table"', ents, "table of figures", L["lot"], prev)

    def _caption(self, kind, caption):
        L = self.L
        p = self.new_par(style="Caption")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if kind == "Figure":
            self.fig_n += 1
            n, label, sep = self.fig_n, L["figure"], L["fig_sep"]
        else:
            self.tab_n += 1
            n, label, sep = self.tab_n, L["table"], L["tab_sep"]
        size = self.T["caption"]
        self.fmt(p.add_run(f"{label} "), bold=True, size=size, color=NAVY)
        r = p.add_run()
        fld_char(r, "begin")
        self.fmt(r, bold=True, size=size, color=NAVY)
        r = p.add_run()
        instr_text(r, f"SEQ {kind} \\* ARABIC")
        r = p.add_run()
        fld_char(r, "separate")
        self.fmt(p.add_run(str(n)), bold=True, size=size, color=NAVY)
        r = p.add_run()
        fld_char(r, "end")
        self.fmt(p.add_run(sep.rstrip() + " " if sep.strip() else " "), bold=True, size=size, color=NAVY)
        self.add_inline(p, caption, size=size)
        return p

    def _resolve_path(self, rel):
        pth = Path(rel)
        cands = [pth] if pth.is_absolute() else [ROOT / rel, self.content_dir / rel]
        for c in cands:
            if c.exists():
                return c
        return None

    def r_fig(self, b, prev):
        path = self._resolve_path(b["path"])
        p = self.new_par()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        if path is None:
            self.warnings.append(f"figure not found: {b['path']}")
            self.fmt(p.add_run(f"[missing figure: {b['path']}]"), color="C00000")
        else:
            width = min(Inches(6.3), self.content_width)
            try:
                from PIL import Image
                with Image.open(path) as im:
                    w, h = im.size
                max_h = Inches(8.2)
                if width * h / w > max_h:
                    width = int(max_h * w / h)
            except Exception:
                pass
            p.add_run().add_picture(str(path), width=width)
            self.n_images += 1
        cap = self._caption("Figure", b["caption"])
        cap.paragraph_format.keep_together = True

    # tables ---------------------------------------------------------------
    @staticmethod
    def _fmt_cell(v, col):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "–"
        cl = str(col).lower()
        if isinstance(v, bool):
            return str(v)
        if isinstance(v, (int,)) or (hasattr(v, "dtype") and "int" in str(getattr(v, "dtype", ""))):
            return f"{int(v)}"
        if isinstance(v, float):
            if "count" in cl or cl.startswith("n_") or "_n_" in cl:
                return f"{int(round(v))}"
            if float(v).is_integer() and abs(v) < 1e15:
                return f"{int(v)}"
            if v != 0 and abs(v) < 1e-4:
                return f"{v:.2e}"
            if abs(v) >= 10000:
                return f"{v:,.1f}"
            if abs(v) >= 100:
                return f"{v:.2f}"
            if abs(v) < 0.01:
                return f"{v:.5f}"
            return f"{v:.4f}"
        s = str(v)
        return s

    def _table_xml(self, table):
        tbl = table._tbl
        tblpr = tbl.tblPr
        tblw = tblpr.find(qn("w:tblW"))
        if tblw is None:
            tblw = OxmlElement("w:tblW")
            tblpr.append(tblw)
        tblw.set(qn("w:type"), "pct")
        tblw.set(qn("w:w"), "5000")
        borders = OxmlElement("w:tblBorders")
        for edge, sz, col in (("top", "12", NAVY), ("bottom", "12", NAVY), ("insideH", "4", BORDER),
                              ("left", "0", "auto"), ("right", "0", "auto"), ("insideV", "0", "auto")):
            el = OxmlElement(f"w:{edge}")
            el.set(qn("w:val"), "single" if sz != "0" else "nil")
            if sz != "0":
                el.set(qn("w:sz"), sz)
                el.set(qn("w:space"), "0")
                el.set(qn("w:color"), col)
            borders.append(el)
        old = tblpr.find(qn("w:tblBorders"))
        if old is not None:
            tblpr.remove(old)
        tblpr.append(borders)
        mar = OxmlElement("w:tblCellMar")
        for edge, w in (("left", "70"), ("right", "70"), ("top", "20"), ("bottom", "20")):
            el = OxmlElement(f"w:{edge}")
            el.set(qn("w:w"), w)
            el.set(qn("w:type"), "dxa")
            mar.append(el)
        tblpr.append(mar)

    def _render_table(self, header, rows, caption, numeric_cols=None):
        if caption is not None:
            cp = self._caption("Table", caption)
            cp.paragraph_format.keep_with_next = True
            cp.paragraph_format.space_after = Pt(3)
        elif self.pending_break:
            self.new_par()
        ncol = len(header)
        table = self.doc.add_table(rows=1 + len(rows), cols=ncol)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = True
        self._table_xml(table)
        size = self.T["table"]
        if ncol >= 8:
            size = max(7.5, size - (1.5 if self.lang == "en" else 2.0))
        elif ncol >= 6:
            size = max(8.0, size - (0.5 if self.lang == "en" else 1.0))
        for j, h in enumerate(header):
            c = table.cell(0, j)
            shade(c, HEADER_FILL)
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.keep_with_next = True
            self.add_inline(p, str(h), size=size, bold=True, color="FFFFFF", count=False)
        tr = table.rows[0]._tr
        trpr = tr.get_or_add_trPr()
        th = OxmlElement("w:tblHeader")
        th.set(qn("w:val"), "true")
        trpr.append(th)
        for i, row in enumerate(rows):
            trp = table.rows[i + 1]._tr.get_or_add_trPr()
            cs = OxmlElement("w:cantSplit")
            cs.set(qn("w:val"), "true")
            trp.append(cs)
            for j in range(ncol):
                val = row[j] if j < len(row) else ""
                c = table.cell(i + 1, j)
                if i % 2 == 1:
                    shade(c, BAND_FILL)
                p = c.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.0
                isnum = bool(re.match(r"^[\-−+]?[\d.,]+(e[\-+]?\d+)?%?$", str(val).strip()))
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if (isnum and j > 0) else WD_ALIGN_PARAGRAPH.LEFT
                self.add_inline(p, str(val), size=size, count=False)
        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)
        sp.paragraph_format.line_spacing = 1.0
        self.n_tables += 1

    def r_csvtable(self, b, prev):
        path = self._resolve_path(b["path"])
        if path is None:
            self.warnings.append(f"table CSV not found: {b['path']}")
            self._render_table(["missing"], [[b["path"]]], b["caption"])
            return
        df = pd.read_csv(path)
        if b["cols"]:
            missing = [c for c in b["cols"] if c not in df.columns]
            if missing:
                self.warnings.append(f"{b['path']}: columns not found {missing}")
            df = df[[c for c in b["cols"] if c in df.columns]]
        if b["maxrows"]:
            df = df.head(b["maxrows"])
        header = [str(c).replace("_", " ") for c in df.columns]
        rows = []
        for _, r in df.iterrows():
            rows.append([self._fmt_cell(r[c] if not hasattr(r[c], "item") else r[c].item(), c)
                         for c in df.columns])
        # escape stray asterisks in data so they are not treated as markup
        rows = [[v.replace("*", "\u2217") if isinstance(v, str) and v.count("*") == 1 else v for v in row]
                for row in rows]
        self._render_table(header, rows, b["caption"])

    def r_pipetable(self, b, prev):
        rows = b["rows"]
        if not rows:
            return
        self._render_table(rows[0], rows[1:], b.get("caption"))

    def r_references(self, b, prev):
        if prev != "heading":
            p = self.doc.add_paragraph(style="Heading 1")
            self.pending_break = False
            self.fmt(p.add_run(self.L["refs"]))
        T = self.T
        for k in self.cite_order:
            n = self.cite_num[k]
            ref = self.refs.get(k)
            p = self.doc.add_paragraph()
            pf = p.paragraph_format
            ind = Cm(1.0)
            pf.left_indent = ind
            pf.first_line_indent = -ind
            pf.tab_stops.add_tab_stop(ind)
            pf.space_after = Pt(3)
            pf.line_spacing = 1.0
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            self.fmt(p.add_run(f"{n}.\t"), size=T["ref"])
            if ref is None:
                self.fmt(p.add_run(f"[unverified key: {k}]"), size=T["ref"], color="C00000")
                continue
            txt, doi, tail = vancouver(ref)
            self.fmt(p.add_run(txt), size=T["ref"])
            if doi:
                self.fmt(p.add_run(" doi:"), size=T["ref"])
                self._hyperlink(p, f"https://doi.org/{doi}", doi, T["ref"])
                self.fmt(p.add_run("."), size=T["ref"])
            if tail:
                self.fmt(p.add_run(" " + tail), size=T["ref"])

    def _hyperlink(self, p, url, text, size):
        rid = p.part.relate_to(url, RT.HYPERLINK, is_external=True)
        h = OxmlElement("w:hyperlink")
        h.set(qn("r:id"), rid)
        from docx.text.run import Run
        r = OxmlElement("w:r")
        h.append(r)
        p._p.append(h)
        run = Run(r, p)
        run.text = text
        self.fmt(run, size=size, color="1F4E99")
        rpr = r.get_or_add_rPr()
        u = OxmlElement("w:u")
        u.set(qn("w:val"), "none")
        rpr.append(u)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--content", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--strict", action="store_true", help="exit 1 on any warning")
    a = ap.parse_args(argv)

    content = Path(a.content)
    text = content.read_text(encoding="utf-8-sig")
    meta, body = parse_front_matter(text)
    blocks = parse_blocks(body)
    refs_path = Path(a.refs)
    refs = json.loads(refs_path.read_text(encoding="utf-8")) if refs_path.exists() else []
    if isinstance(refs, dict):
        refs = refs.get("references") or list(refs.values())
    b = Builder(meta, blocks, refs, content.parent)
    doc = b.render()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))

    print(f"[build] language={b.lang} out={out}")
    print(f"[build] words~{b.words} figures={b.n_images}/{len(b.figures)} tables={b.n_tables} "
          f"equations={b.eq_n} refs_cited={len(b.cite_order)} refs_available={len(b.refs)}")
    for i, c in enumerate(b.figures, 1):
        print(f"  {b.L['figure']} {i}: {c[:70]}")
    for i, c in enumerate(b.tables, 1):
        print(f"  {b.L['table']} {i}: {c[:70]}")
    if b.warnings:
        print(f"[build] {len(b.warnings)} WARNING(S):")
        for w in dict.fromkeys(b.warnings):
            print("   - " + w)
        if a.strict:
            sys.exit(1)
    else:
        print("[build] no warnings")


if __name__ == "__main__":
    main()
