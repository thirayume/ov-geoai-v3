"""Independent verifier for the OV-GeoAI-v3 Full Research Report (EN + TH .docx).

Owner: report-verifier.  Read-only with respect to every other file: it only reads the
content_*.md sources, the built .docx files, the verified reference registry and the
project metric artifacts, then (re)writes the *automated* part of
``reports/full_research/verification_report.md``.  Anything placed between
``<!-- MANUAL START -->`` and ``<!-- MANUAL END -->`` in that file is preserved.

Checks (numbering follows the verifier brief, board #42):
  C1  citations: every [@key] exists in verified_references.json; every cited ref has a
      DOI/PMID/arXiv id; docx numbering sequential by first appearance; reference list
      length == cited keys; list order matches md first appearance; no orphans.
  C2  registry completeness: required JSON fields filled and verified == true.
  C3  numbers: headline whitelist present + near-miss mismatch detection; every decimal /
      unit-bearing numeric claim traced to a pool of values from the project artifacts.
  C4  decadal coverage in Results 4.5: 2030..2100 + 2125, 2150 x SSP2-4.5/SSP5-8.5 x
      Bsg/Bf/Bss.
  C5  forbidden tokens (CASCAP / Project 84 / p84 / Fig09_Project84 / Table9).
  C6  structure: chapters 1-5, References, Appendix A, 4.x Discussion-and-Conclusions,
      figure/table cross-references, image/table counts, word count, placeholders.
  C7  docx integrity (zip CRC + re-open) and Thai-capable fonts on Thai runs.
  C8  AI-style phrase scan with counts.

Usage:
  python verify_full_report.py [--lang en|th|both] [--no-write]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import zipfile
from collections import Counter, OrderedDict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FR = ROOT / "reports" / "full_research"
REFS_JSON = FR / "verified_references.json"
FACTS_JSON = FR / "analysis_facts.json"
REPORT_MD = FR / "verification_report.md"

DOCS = {
    "en": {"md": FR / "content_EN.md", "docx": ROOT / "reports" / "OV_GeoAI_v3_Full_Research_Report_EN.docx"},
    "th": {"md": FR / "content_TH.md", "docx": ROOT / "reports" / "OV_GeoAI_v3_Full_Research_Report_TH.docx"},
}

AUTHOR_PLACEHOLDER = "[Author Names / Corresponding Author]"
THAI_RE = re.compile(r"[\u0E00-\u0E7F]")
THAI_FONTS = {
    "th sarabun new", "th sarabunpsk", "th sarabun psk", "sarabun", "leelawadee ui", "leelawadee",
    "tahoma", "cordia new", "cordiaupc", "angsana new", "angsanaupc", "browallia new", "browalliaupc",
    "noto sans thai", "noto serif thai", "th niramit as", "th krub", "th k2d july8", "th chakra petch",
    "th fah kwang", "th baijam", "th charmonman", "th kodchasal", "th mali grade6", "th srisakdi",
    "th charm of au", "th koho", "th niramit", "freesia upc", "dilleniaupc", "eucrosiaupc",
    "irisupc", "jasmineupc", "kodchiangupc", "lilyupc", "segoe ui", "arial unicode ms",
}

PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "INFO"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def w(tag: str) -> str:
    return f"{{{W_NS}}}{tag}"


# ---------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------
class Check:
    def __init__(self, cid: str, title: str):
        self.cid, self.title = cid, title
        self.status = PASS
        self.lines: list[str] = []

    def fail(self, msg: str):
        self.status = FAIL
        self.lines.append(f"FAIL: {msg}")

    def warn(self, msg: str):
        if self.status != FAIL:
            self.status = WARN
        self.lines.append(f"WARN: {msg}")

    def info(self, msg: str):
        self.lines.append(msg)


def read_csv_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def to_float(s) -> float | None:
    try:
        if s is None or isinstance(s, bool):
            return None
        v = float(str(s).strip())
        if v != v or v in (float("inf"), float("-inf")):
            return None
        return v
    except (TypeError, ValueError):
        return None


def walk_numbers(obj, out: list[float]):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, str):
        v = to_float(obj)
        if v is not None:
            out.append(v)
        else:
            s = obj.strip()
            if s.startswith("{") or s.startswith("["):
                try:
                    walk_numbers(json.loads(s), out)
                except Exception:
                    pass
    elif isinstance(obj, dict):
        for k, v in obj.items():
            walk_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            walk_numbers(v, out)


def fmt_round(v: float, d: int, mode: str) -> str:
    v = abs(v)
    if mode == "half_up":
        q = Decimal(1).scaleb(-d)
        return str(Decimal(repr(v)).quantize(q, rounding=ROUND_HALF_UP))
    return f"{v:.{d}f}"


# ---------------------------------------------------------------------------------------
# value pool built from project artifacts (C3)
# ---------------------------------------------------------------------------------------
class ValuePool:
    def __init__(self):
        self.values: list[float] = []
        self.sources: list[str] = []
        self._sets: dict[int, set[str]] = {}

    def add_many(self, vals, src: str):
        for v in vals:
            if v is None:
                continue
            self.values.append(float(v))
            self.sources.append(src)

    def build(self):
        uniq = sorted(set(round(v, 10) for v in self.values))
        for d in range(0, 7):
            s = set()
            for v in uniq:
                for scale in (1.0, 100.0):
                    x = v * scale
                    if abs(x) > 1e9:
                        continue
                    s.add(fmt_round(x, d, "even"))
                    s.add(fmt_round(x, d, "half_up"))
            self._sets[d] = s

    def match(self, token: str) -> bool:
        t = token.replace(",", "").lstrip("+-−").strip()
        if not t:
            return False
        d = len(t.split(".")[1]) if "." in t else 0
        if d > 6:
            t = fmt_round(float(t), 6, "even")
            d = 6
        return t in self._sets.get(d, set())


def build_pool(chk: Check) -> ValuePool:
    pool = ValuePool()
    csv_paths = []
    csv_paths += sorted((ROOT / "models" / "metrics").glob("*.csv"))
    csv_paths += [ROOT / "data" / "forecasts" / "migration_summary_cmip6.csv"]
    csv_paths += [p for p in sorted((ROOT / "reports" / "dissertation_assets" / "tables").glob("*.csv"))
                  if "Table9" not in p.name and "Project84" not in p.name]
    csv_paths += sorted((FR / "tables").glob("*.csv")) if (FR / "tables").exists() else []
    for p in csv_paths:
        if not p.exists():
            chk.warn(f"source missing: {p.relative_to(ROOT)}")
            continue
        try:
            rows = read_csv_rows(p)
        except Exception as e:  # pragma: no cover
            chk.warn(f"cannot read {p.name}: {e}")
            continue
        vals: list[float] = []
        for r in rows:
            walk_numbers(list(r.values()), vals)
        pool.add_many(vals, p.name)
    for jp in (FACTS_JSON, ROOT / "models" / "artifacts" / "conformal_quantiles.json"):
        if jp.exists():
            vals = []
            walk_numbers(json.loads(jp.read_text(encoding="utf-8")), vals)
            pool.add_many(vals, jp.name)
        else:
            chk.warn(f"source missing: {jp.relative_to(ROOT)}")
    # include canonical technical report tables + species_config.yaml
    for txt_src in (ROOT / "reports" / "OV_GeoAI_v3_Research_Report.md", ROOT / "config" / "species_config.yaml"):
        if txt_src.exists():
            vals = [to_float(m.group(0).replace(",", "")) for m in re.finditer(r"-?\d+(?:,\d{3})*(?:\.\d+)?", txt_src.read_text(encoding="utf-8"))]
            pool.add_many([v for v in vals if v is not None], txt_src.name)
    # derived: pairwise differences / relative % within benchmark summary metric columns
    bs = ROOT / "models" / "metrics" / "benchmark_summary.csv"
    if bs.exists():
        rows = read_csv_rows(bs)
        der = []
        for col in rows[0].keys():
            vals = [to_float(r[col]) for r in rows]
            if any(v is None for v in vals):
                continue
            for a in vals:
                for b in vals:
                    if a == b:
                        continue
                    der.append(a - b)
                    if b:
                        der.append((a - b) / b)
                        der.append(a / b)
        pool.add_many(der, "benchmark_summary(derived)")
    mg = ROOT / "data" / "forecasts" / "migration_summary_cmip6.csv"
    if mg.exists():
        rows = read_csv_rows(mg)
        der = []
        by = {(r["scenario"], r["year"]): r for r in rows}
        for r in rows:
            b, s = to_float(r.get("mean_risk_base")), to_float(r.get("mean_risk_scen"))
            if b and s is not None:
                der += [(s - b) / b, s / b, b - s]
            other = by.get(("SSP585" if r["scenario"] == "SSP245" else "SSP245", r["year"]))
            if other:
                for k, v in r.items():
                    a, c = to_float(v), to_float(other.get(k))
                    if a is not None and c is not None:
                        der.append(a - c)
                        if c:
                            der.append(a / c)
        tm = {(r["scenario"], r["year"]): to_float(r.get("tmean_national_c")) for r in rows}
        for (sc, yr), t in tm.items():
            if t is not None and tm.get((sc, "2020")) is None:
                der.append(t - 26.91)  # baseline implied by delta_t (2020 national mean)
        pool.add_many(der, "migration(derived)")
    pool.build()
    chk.info(f"value pool: {len(pool.values)} numbers from {len(set(pool.sources))} sources")
    return pool


# headline whitelist: (label, canonical value, accepted renderings must round-match)
HEADLINES = [
    ("M5 test RMSE", 0.011429, False), ("M5 MAE", 0.008499, False), ("M5 R2", 0.996609, True), ("M5 PICP90", 0.911839, True),
    ("M5 AUROC_HighRisk", 0.999866, False), ("M5 F1_HighRisk", 0.997447, False), ("M1 RMSE", 0.011974, False),
    ("M1 PICP90", 0.909022, True), ("M1 AUROC", 0.999849, False), ("M4 RMSE", 0.012115, False),
    ("M4 R2", 0.996191, False), ("M4 AUROC", 0.999832, False), ("M0 RMSE", 0.167649, False), ("M0 R2", 0.270466, False),
    ("Friedman chi2", 268.8636, False), ("Nemenyi CD", 1.5966, False),
    ("SSP585-2100 Tmean", 30.32, False), ("SSP585-2100 dT", 3.41, False), ("SSP585-2100 risk", 0.2981, False),
    ("baseline risk", 0.7218, False), ("SSP585-2100 centroid km", 128.08, False), ("SSP585-2100 Bf km", 219.36, False),
    ("SSP585-2100 elevation m", 82.18, False), ("SSP245-2100 Tmean", 28.49, False), ("SSP245-2100 dT", 1.57, False),
    ("SSP245-2100 risk", 0.5776, False), ("SSP245-2100 centroid km", 38.72, False), ("SSP245-2100 Bf km", 103.80, False),
    ("mu_s a", 0.001071, False), ("mu_s b", 0.426923, False), ("mu_s R2", 0.9605, False), ("aestivation air t50", 30.0742, False),
    ("aestivation water t50", 28.1030, False), ("fish Briere T0", 15.0867, False),
]
HEADLINE_INTS = [("species-turnover Tambons SSP585-2100", "903"), ("Tambons", "5,926|5926"),
                 ("provinces", "77"), ("southern Tambons", "1,053|1053"), ("Friedman blocks", "72")]


def renderings(v: float) -> set[str]:
    out = set()
    for d in range(1, 7):
        for mode in ("even", "half_up"):
            s = fmt_round(v, d, mode)
            out.add(s)
            if float(s) != 0:
                out.add(s.rstrip("0").rstrip(".") if "." in s else s)
    if abs(v) < 1.5:
        for d in range(0, 3):
            for mode in ("even", "half_up"):
                out.add(fmt_round(v * 100, d, mode))
    return {s for s in out if s and s not in ("0", "1", "0.0", "1.0")}


NUM_RE = re.compile(r"(?<![\w.])[-−+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?(?![\w])|(?<![\w.])[-−+]?\d+\.\d+")
UNIT_AFTER_RE = re.compile(r"^\s*(km|°C|° C|m\b|%|กม|เมตร|องศา|ม\.)")
DEC_RE = re.compile(r"(?<![\w.\d])[-−+]?\d+\.\d+(?![\d])")


def numeric_claims(text: str):
    """Yield (token, context) for decimal numbers and unit-bearing integers."""
    for m in re.finditer(r"(?<![\w.\d/])[-−+]?\d+(?:,\d{3})*(?:\.\d+)?(?![\d])", text):
        tok = m.group(0)
        after = text[m.end(): m.end() + 8]
        is_dec = "." in tok
        has_unit = bool(UNIT_AFTER_RE.match(after))
        if not (is_dec or has_unit):
            continue
        # skip version-like / section numbers (4.5, 3.2) when followed by heading-ish context
        core = tok.replace(",", "").lstrip("+-−")
        if is_dec and re.fullmatch(r"[1-6]\.\d", core) and not has_unit:
            before = text[max(0, m.start() - 12): m.start()]
            if re.search(r"(Section|Sections|Chapter|หัวข้อ|ส่วนที่|บทที่|§)\s*$", before) or text[m.end():m.end()+1] == ".":
                continue
        if re.fullmatch(r"\d\.\d\.\d", core):
            continue
        yield tok, text[max(0, m.start() - 45): m.end() + 25].replace("\n", " ")


# ---------------------------------------------------------------------------------------
# markdown source parsing
# ---------------------------------------------------------------------------------------
CITE_GROUP_RE = re.compile(r"\[(@[^\[\]]+?)\]")
FIG_RE = re.compile(r"^\[\[FIG:\s*(.+?)\s*\|\s*(.+?)\s*\]\]\s*$")
TAB_RE = re.compile(r"^\[\[TABLE:\s*(.+?)\s*\|\s*(.+?)(?:\s*\|\s*(.*?))?(?:\s*\|\s*(\d+))?\s*\]\]\s*$")


def parse_md(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    fm = {}
    body_start = 0
    if lines and lines[0].strip() == "---":
        for i in range(1, len(lines)):
            if lines[i].strip() == "---":
                body_start = i + 1
                break
            if ":" in lines[i]:
                k, v = lines[i].split(":", 1)
                fm[k.strip()] = v.strip()
    heads, figs, tabs, keys_order = [], [], [], []
    cite_keys_all = []
    for ln_no, ln in enumerate(lines[body_start:], start=body_start + 1):
        m = re.match(r"^(#{1,4})\s+(.*)$", ln)
        if m:
            heads.append((len(m.group(1)), m.group(2).strip(), ln_no))
        fm_ = FIG_RE.match(ln.strip())
        if fm_:
            figs.append((fm_.group(1), fm_.group(2), ln_no))
        tm_ = TAB_RE.match(ln.strip())
        if tm_:
            tabs.append((tm_.group(1), tm_.group(2), tm_.group(3), ln_no))
        for g in CITE_GROUP_RE.finditer(ln):
            for k in re.split(r"[;,]", g.group(1)):
                k = k.strip().lstrip("@").strip()
                if k:
                    cite_keys_all.append((k, ln_no))
                    if k not in keys_order:
                        keys_order.append(k)
    return {"text": text, "lines": lines, "fm": fm, "heads": heads, "figs": figs, "tabs": tabs,
            "keys_order": keys_order, "cites": cite_keys_all}


# ---------------------------------------------------------------------------------------
# docx parsing
# ---------------------------------------------------------------------------------------
def iter_blocks(doc):
    """Yield ('p', Paragraph) / ('t', Table) in body order."""
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    for child in doc.element.body.iterchildren():
        if child.tag == w("p"):
            yield "p", Paragraph(child, doc)
        elif child.tag == w("tbl"):
            yield "t", Table(child, doc)


def heading_level(p) -> int:
    try:
        name = p.style.name or ""
    except Exception:
        name = ""
    m = re.match(r"Heading\s*(\d)", name)
    if m:
        return int(m.group(1))
    if name == "Title":
        return 0
    return -1


def table_text_rows(t) -> list[list[str]]:
    rows = []
    for r in t.rows:
        try:
            rows.append([c.text.strip() for c in r.cells])
        except Exception:
            rows.append([])
    return rows


def parse_docx(path: Path) -> dict:
    import docx
    doc = docx.Document(str(path))
    blocks = []  # dicts: kind, level, text, style, rows(for tables), para
    for kind, obj in iter_blocks(doc):
        if kind == "p":
            blocks.append({"kind": "p", "level": heading_level(obj), "text": obj.text, "style": obj.style.name if obj.style is not None else "", "obj": obj})
        else:
            rows = table_text_rows(obj)
            blocks.append({"kind": "t", "level": -1, "text": "\n".join(" | ".join(r) for r in rows), "rows": rows, "obj": obj})
    n_images = len(doc.inline_shapes)
    blip_count = sum(1 for _ in doc.element.body.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}blip"))
    return {"doc": doc, "blocks": blocks, "n_images": n_images, "n_blips": blip_count, "n_tables": len(doc.tables)}


def section_blocks(blocks, start_pred, stop_level: int):
    """Return blocks after the first heading matching start_pred until next heading <= stop_level."""
    out, on = [], False
    for b in blocks:
        if b["kind"] == "p" and b["level"] >= 1:
            if on and b["level"] <= stop_level:
                break
            if not on and start_pred(b):
                on = True
                continue
        if on:
            out.append(b)
    return out


# ---------------------------------------------------------------------------------------
# language-specific vocab
# ---------------------------------------------------------------------------------------
VOCAB = {
    "en": {
        "disc": re.compile(r"Discussion\s*(and|&)\s*Conclusions?", re.I),
        "refs_head": re.compile(r"^\s*(\d+\.?\s*)?(Chapter\s+\d+[.:]?\s*)?References\b", re.I),
        "appA": re.compile(r"Appendix\s+A\b", re.I),
        "chapter": re.compile(r"^\s*(?:Chapter\s+)?([1-9])(?:[.:\s]|$)", re.I),
        "fig_cap": re.compile(r"^\s*Figure\s+([A-Z]?\d+)[.:]"),
        "tab_cap": re.compile(r"^\s*Table\s+([A-Z]?\d+)[.:]"),
        "fig_ref": re.compile(r"\b(?:Figures?|Figs?\.)\s+((?:[A-Z]?\d{1,2}(?!\d)[a-z]?(?:\s*[–\-]\s*[A-Z]?\d{1,2}(?!\d))?(?:\s*(?:,|and|&)\s*)?)+)"),
        "tab_ref": re.compile(r"\bTables?\s+((?:[A-Z]?\d{1,2}(?!\d)(?:\s*[–\-]\s*[A-Z]?\d{1,2}(?!\d))?(?:\s*(?:,|and|&)\s*)?)+)"),
        "results": re.compile(r"^\s*4\.([1-9])\b"),
        "s45": re.compile(r"^\s*4\.5\b"),
    },
    "th": {
        "disc": re.compile(r"อภิปรายผล\s*และ\s*สรุป"),
        "refs_head": re.compile(r"(เอกสารอ้างอิง|บรรณานุกรม|References)"),
        "appA": re.compile(r"(ภาคผนวก\s*ก|Appendix\s+A)"),
        "chapter": re.compile(r"^\s*(?:บทที่\s*)([1-9])"),
        "fig_cap": re.compile(r"^\s*ภาพที่\s*([A-Zก-ฮ]?\d+)"),
        "tab_cap": re.compile(r"^\s*ตารางที่\s*([A-Zก-ฮ]?\d+)"),
        "fig_ref": re.compile(r"ภาพที่\s*((?:[A-Zก-ฮ]?\d+(?:\s*[–\-]\s*[A-Zก-ฮ]?\d+)?(?:\s*(?:,|และ|ถึง)\s*)?)+)"),
        "tab_ref": re.compile(r"ตารางที่\s*((?:[A-Zก-ฮ]?\d+(?:\s*[–\-]\s*[A-Zก-ฮ]?\d+)?(?:\s*(?:,|และ|ถึง)\s*)?)+)"),
        "results": re.compile(r"^\s*4\.([1-9])\b"),
        "s45": re.compile(r"^\s*4\.5\b"),
    },
}


def expand_refs(s: str) -> list[str]:
    out = []
    for part in re.split(r"\s*(?:,|and|&|และ)\s*", s):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^([A-Zก-ฮ]?)(\d+)[a-z]?\s*(?:[–\-]|ถึง)\s*([A-Zก-ฮ]?)(\d+)$", part)
        if m:
            p1, a, p2, b = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
            if p1 == p2 and b >= a and b - a < 30:
                out += [f"{p1}{i}" for i in range(a, b + 1)]
                continue
        m = re.match(r"^([A-Zก-ฮ]?\d+)", part)
        if m:
            out.append(m.group(1))
    return out


# ---------------------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------------------
REQ_FIELDS = ["key", "authors", "title", "journal", "year", "url", "source_api", "topic", "verified"]


def load_refs(chk: Check):
    if not REFS_JSON.exists():
        chk.fail(f"{REFS_JSON.relative_to(ROOT)} missing")
        return {}
    try:
        data = json.loads(REFS_JSON.read_text(encoding="utf-8"))
    except Exception as e:
        chk.fail(f"verified_references.json is not valid JSON: {e}")
        return {}
    refs = OrderedDict()
    dupes = [k for k, c in Counter(r.get("key") for r in data).items() if c > 1]
    if dupes:
        chk.fail(f"duplicate keys: {dupes}")
    dois = Counter((r.get("doi") or "").lower() for r in data if r.get("doi"))
    dd = [d for d, c in dois.items() if c > 1]
    if dd:
        chk.fail(f"duplicate DOIs (same work under two keys): {dd}")
    for r in data:
        refs[r.get("key")] = r
    return refs


def check_registry(refs: dict, chk: Check):
    bad = 0
    topics = Counter()
    for k, r in refs.items():
        topics[r.get("topic")] += 1
        miss = [f for f in REQ_FIELDS if r.get(f) in (None, "", [], {})]
        if r.get("verified") is not True:
            chk.fail(f"{k}: verified != true")
            bad += 1
        if not (r.get("doi") or r.get("pmid") or r.get("arxiv") or r.get("openalex_id")):
            chk.fail(f"{k}: no DOI / PMID / arXiv / OpenAlex id")
            bad += 1
        elif not (r.get("doi") or r.get("pmid") or r.get("arxiv")):
            chk.info(f"{k}: verified via OpenAlex ({r.get('openalex_id')}; no Crossref DOI/arXiv)")
        if miss:
            if set(miss) <= {"journal"} and r.get("arxiv"):
                continue
            (chk.fail if {"authors", "title", "year", "key"} & set(miss) else chk.warn)(f"{k}: empty fields {miss}")
            bad += 1
        if r.get("doi") and not re.match(r"^10\.\d{4,9}/\S+$", str(r["doi"])):
            chk.warn(f"{k}: DOI not in bare '10.xxxx/...' form: {r['doi']}")
        if r.get("pmid") and not re.fullmatch(r"\d{5,9}", str(r["pmid"])):
            chk.warn(f"{k}: odd PMID {r['pmid']}")
        if r.get("arxiv") and not re.match(r"^(\d{4}\.\d{4,5}|[a-z\-]+/\d{7})(v\d+)?$", str(r["arxiv"])):
            chk.warn(f"{k}: odd arXiv id {r['arxiv']}")
        if k and not re.fullmatch(r"[a-z][a-z\-']*\d{4}[a-z]?", k):
            chk.warn(f"key '{k}' does not follow surname+year convention")
        yr = r.get("year")
        if isinstance(yr, (int, str)) and str(yr).isdigit() and not (1900 <= int(yr) <= 2026):
            chk.warn(f"{k}: suspicious year {yr}")
    chk.info(f"{len(refs)} registry entries; topics: {dict(topics)}")


CIT_NUM_RE = re.compile(r"\[(\d+(?:\s*[–\-]\s*\d+)?(?:\s*,\s*\d+(?:\s*[–\-]\s*\d+)?)*)\]")


def expand_cite_nums(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        part = part.strip()
        m = re.match(r"(\d+)\s*[–\-]\s*(\d+)", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            out += list(range(a, b + 1)) if b >= a else [a, b]
        elif part.isdigit():
            out.append(int(part))
    return out


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def check_citations(lang, md, dx, refs, chk: Check):
    v = VOCAB[lang]
    keys = md["keys_order"]
    unknown = sorted({k for k, _ in md["cites"] if k not in refs})
    for k in unknown:
        lines = [ln for kk, ln in md["cites"] if kk == k][:5]
        chk.fail(f"[@{k}] not in verified_references.json (md lines {lines})")
    for k in keys:
        r = refs.get(k)
        if r and not (r.get("doi") or r.get("pmid") or r.get("arxiv") or r.get("openalex_id")):
            chk.fail(f"cited {k} lacks DOI/PMID/arXiv/OpenAlex id")
        if r and r.get("verified") is not True:
            chk.fail(f"cited {k} not verified:true")
    chk.info(f"md: {len(md['cites'])} citation instances, {len(keys)} unique keys")
    if "[[REFERENCES]]" not in md["text"]:
        chk.fail("md lacks [[REFERENCES]] marker")
    leftover = re.findall(r"\[@[^\]]*\]", "\n".join(b["text"] for b in dx["blocks"]))
    if leftover:
        chk.fail(f"docx contains unresolved citation markup: {leftover[:5]}")
    # docx numbering
    blocks = dx["blocks"]
    in_refs = False
    ref_entries = []
    seq_nums = []
    for b in blocks:
        if b["kind"] == "p" and b["level"] >= 1:
            if v["refs_head"].search(b["text"]) and b["level"] <= 2:
                in_refs = True
                continue
            elif in_refs and b["level"] <= 1:
                in_refs = False
        if in_refs:
            if b["kind"] == "p" and b["text"].strip():
                ref_entries.append(b["text"].strip())
            continue
        for m in CIT_NUM_RE.finditer(b["text"]):
            before = b["text"][max(0, m.start() - 12): m.start()]
            if re.search(r"(H|horizons?)\s*=\s*$", before, re.I):
                continue
            nums = expand_cite_nums(m.group(1))
            if 0 in nums or any(n > 400 for n in nums):
                continue
            seq_nums.append(sorted(nums))
    seen = []
    maxn = 0
    order_errors = []
    for grp in seq_nums:
        for n in grp:
            if n not in seen:
                if n != maxn + 1:
                    order_errors.append(f"first appearance of [{n}] after max [{maxn}]")
                seen.append(n)
                maxn = max(maxn, n)
    if order_errors:
        chk.fail(f"citation numbers not sequential by first appearance ({len(order_errors)}): {order_errors[:5]}")
    n_cited = len(seen)
    chk.info(f"docx: {sum(len(g) for g in seq_nums)} numbered citation instances, {n_cited} distinct numbers, max [{maxn}]")
    if n_cited and set(seen) != set(range(1, maxn + 1)):
        chk.fail(f"gaps in citation numbering: missing {sorted(set(range(1, maxn + 1)) - set(seen))[:10]}")
    chk.info(f"docx reference list: {len(ref_entries)} entries")
    if not ref_entries:
        chk.fail("no reference list found in docx (heading References / เอกสารอ้างอิง)")
    else:
        if len(ref_entries) != len(keys):
            chk.fail(f"reference list has {len(ref_entries)} entries but md cites {len(keys)} unique keys (orphans or missing)")
        if maxn and len(ref_entries) != maxn:
            chk.fail(f"reference list length {len(ref_entries)} != highest in-text number {maxn}")
        mism = []
        for i, k in enumerate(keys):
            if i >= len(ref_entries) or k not in refs:
                continue
            t = norm(refs[k].get("title", ""))[:35]
            if t and t not in norm(ref_entries[i]):
                mism.append(f"#{i+1} expected {k}")
        if mism:
            chk.fail(f"reference list order/content does not match first-appearance key order: {mism[:6]}")
        no_id = [i + 1 for i, e in enumerate(ref_entries)
                 if not re.search(r"(doi|10\.\d{4,9}/|PMID|arXiv|pubmed|OpenAlex:\s*W\d+)", e, re.I)]
        if no_id:
            chk.fail(f"reference entries without persistent identifier text: {no_id[:10]}")
    uncited = [k for k in refs if k not in keys]
    if uncited:
        chk.info(f"registry entries not cited in this edition ({len(uncited)}; not rendered, OK): {uncited[:40]}")


def doc_plain_text(dx, include_tables=True) -> str:
    return "\n".join(b["text"] for b in dx["blocks"] if include_tables or b["kind"] == "p")


def check_numbers(lang, md, dx, pool: ValuePool, chk: Check):
    v = VOCAB[lang]
    blocks = dx["blocks"]
    # exclude reference list + table cells (tables come straight from CSVs) from claim scan
    prose = []
    in_refs = False
    for b in blocks:
        if b["kind"] == "p" and b["level"] >= 1:
            if v["refs_head"].search(b["text"]) and b["level"] <= 2:
                in_refs = True
            elif in_refs and b["level"] <= 1:
                in_refs = False
        if in_refs or b["kind"] != "p":
            continue
        prose.append(b["text"])
    prose_txt = "\n".join(prose)
    full_txt = doc_plain_text(dx)
    # headline presence + near-miss
    missing = []
    for label, val, _ in HEADLINES:
        if not any(re.search(r"(?<![\d.])" + re.escape(r) + r"(?!\d)", full_txt) for r in renderings(val)):
            missing.append(f"{label}={val}")
    if missing:
        chk.warn(f"headline metrics not found anywhere in docx ({len(missing)}): {missing}")
    for label, pat in HEADLINE_INTS:
        if not re.search(r"(?<![\d,.])(" + pat + r")(?![\d,])", full_txt):
            chk.warn(f"headline count not found: {label} ({pat})")
    untraced, near = [], []
    total = 0
    seen = set()
    head_rend = {label: renderings(val) for label, val, _ in HEADLINES}
    soft_near = []
    for tok, ctx in numeric_claims(prose_txt):
        total += 1
        core = tok.replace(",", "").lstrip("+-−")
        try:
            x = float(core)
        except ValueError:
            continue
        if pool.match(tok):
            continue
        if "." not in core and 1900 <= x <= 2200:
            continue
        if re.search(r"°\s*[NSEW]", ctx):
            continue  # geographic coordinates
        hit = None
        for label, val, pct_ok in HEADLINES:
            cands = (val, val * 100) if pct_ok else (val,)
            for cand in cands:
                if cand and 0 < abs(x - cand) / abs(cand) <= 0.005:
                    hit = (label, val)
        key = (tok, ctx[:40])
        if key in seen:
            continue
        seen.add(key)
        if hit:
            near.append(f"'{tok}' vs {hit[0]}={hit[1]} … {ctx}")
        else:
            untraced.append(f"'{tok}' … {ctx}")
    if near:
        for n in near[:40]:
            chk.fail(f"near-miss of headline value (does not round-match): {n}")
    if soft_near:
        chk.warn(f"{len(soft_near)} numbers within 2% of a headline value but not its rounding (verify they refer to a different quantity):")
        for n in soft_near[:40]:
            chk.info(f"  near: {n}")
    chk.info(f"numeric claims scanned in prose: {total}; untraceable: {len(untraced)}; near-miss: {len(near)}")
    if untraced:
        chk.warn(f"{len(untraced)} numeric claims not traceable to the artifact pool (review list below)")
        for u in untraced[:150]:
            chk.info(f"  untraced: {u}")
        if len(untraced) > 150:
            chk.info(f"  ... {len(untraced) - 150} more")


TAXA = {
    "Bsg": re.compile(r"(Bsg|Bs\.\s?g\.|B\.\s?s\.\s?goniomphalos|goniomphalos)", re.I),
    "Bf": re.compile(r"(\bBf\b|B\.\s?f\.|funiculata)", re.I),
    "Bss": re.compile(r"(\bBss\b|Bs\.\s?s\.|siamensis\s+siamensis|s\.\s?siamensis)", re.I),
}
SCEN = {
    "SSP2-4.5": re.compile(r"SSP\s?2[\-–]?\s?4\.5|SSP245|SSP2\b", re.I),
    "SSP5-8.5": re.compile(r"SSP\s?5[\-–]?\s?8\.5|SSP585|SSP5\b", re.I),
}
YEARS = [2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100, 2125, 2150]


def check_decades(lang, md, dx, chk: Check):
    v = VOCAB[lang]
    sec = section_blocks(dx["blocks"], lambda b: b["level"] in (2, 3) and v["s45"].search(b["text"]), 2)
    if not sec:
        chk.fail("Results 4.5 section not found in docx (heading starting '4.5')")
        return
    txt = "\n".join(b["text"] for b in sec)
    for y in YEARS:
        if str(y) not in txt:
            chk.fail(f"year {y} absent from section 4.5")
    for t, rx in TAXA.items():
        if not rx.search(txt):
            chk.fail(f"taxon {t} not mentioned in section 4.5")
    for s, rx in SCEN.items():
        if not rx.search(txt):
            chk.fail(f"scenario {s} not mentioned in section 4.5")
    # tabular coverage: (taxon, scenario, year) triples from both long and wide tables in 4.5
    cov = {t: set() for t in TAXA}
    for b in sec:
        if b["kind"] != "t" or not b["rows"]:
            continue
        hdr_cells = b["rows"][0]
        header = " ".join(hdr_cells)
        head_taxa = {t for t, rx in TAXA.items() if rx.search(header)}
        # wide-table support: years in column headers
        col_years = {}
        for ci, hc in enumerate(hdr_cells):
            for y in YEARS:
                if re.search(rf"(?<!\d){y}(?!\d)", hc):
                    col_years[ci] = y
        for row in b["rows"][1:]:
            rt = " ".join(row)
            sc = [s for s, rx in SCEN.items() if rx.search(rt)]
            row_taxa = {t for t, rx in TAXA.items() if rx.search(rt)} or head_taxa
            yrs = [y for y in YEARS if re.search(rf"(?<!\d){y}(?!\d)", rt)]
            if col_years:
                yrs += [y for ci, y in col_years.items() if ci < len(row) and row[ci].strip() not in ("", "-", "—")]
            for t in row_taxa:
                for s in sc:
                    for y in yrs:
                        cov[t].add((s, y))
    need = {(s, y) for s in SCEN for y in YEARS}
    for t in TAXA:
        miss = sorted(need - cov[t])
        if miss:
            chk.fail(f"{t}: tables in 4.5 lack {len(miss)} scenario×decade cells, e.g. {miss[:6]}")
        else:
            chk.info(f"{t}: all 20 scenario×decade cells present in 4.5 tables")
    # extrapolation flag
    if not re.search(r"(extrapolat|นอกช่วง|การประมาณค่านอก|เอ็กซ์ทราโพเลต|extrapolation)", txt, re.I):
        chk.fail("2125/2150 not explicitly flagged as extrapolation in 4.5")


FORBIDDEN_HARD = [r"CASCAP", r"Project\s*84", r"Project84", r"\bp84", r"Fig09_Project84", r"Table9", r"โครงการ\s*84"]


def check_forbidden(lang, md, dx, chk: Check):
    texts = {"md": md["text"], "docx": doc_plain_text(dx)}
    # also docx raw XML (alt text, image names)
    for where, t in texts.items():
        for pat in FORBIDDEN_HARD:
            hits = [m.group(0) for m in re.finditer(pat, t, re.I)]
            if hits:
                ctx = [t[max(0, m.start() - 40): m.end() + 40].replace("\n", " ") for m in re.finditer(pat, t, re.I)][:3]
                chk.fail(f"{where}: forbidden '{pat}' x{len(hits)}: {ctx}")
    for p, _, ln in md["figs"]:
        if "Project84" in p or "CASCAP" in p:
            chk.fail(f"md line {ln}: forbidden figure {p}")
    try:
        with zipfile.ZipFile(DOCS[lang]["docx"]) as z:
            raw = " ".join(z.read(n).decode("utf-8", "ignore") for n in z.namelist() if n.endswith(".xml") or n.endswith(".rels"))
        for pat in FORBIDDEN_HARD:
            if re.search(pat, raw, re.I):
                chk.fail(f"docx XML (incl. alt text/metadata) contains '{pat}'")
    except Exception:
        pass


PLACEHOLDER_RE = re.compile(r"\b(TODO|TBD|TBA|FIXME|XXX+|lorem|ipsum)\b|\?\?\?|\[citation needed\]|\[\[|\]\]|\$\$|\*\*", re.I)


def check_structure(lang, md, dx, chk: Check):
    v = VOCAB[lang]
    blocks = dx["blocks"]
    h1 = [b["text"].strip() for b in blocks if b["kind"] == "p" and b["level"] == 1]
    chk.info(f"docx Heading-1 ({len(h1)}): {h1}")
    chapters = set()
    for t in h1:
        m = v["chapter"].match(t)
        if m:
            chapters.add(int(m.group(1)))
    for c in range(1, 6):
        if c not in chapters:
            chk.fail(f"chapter {c} heading not found among Heading-1")
    if not any(v["refs_head"].search(t) for t in h1):
        chk.fail("References chapter heading not found among Heading-1")
    if not any(v["appA"].search(t) for t in h1):
        chk.fail("Appendix A heading not found among Heading-1")
    # results subsections with discussion
    heads = [(b["level"], b["text"].strip()) for b in blocks if b["kind"] == "p" and b["level"] >= 1]
    res_idx = [(i, lv, t) for i, (lv, t) in enumerate(heads) if lv == 2 and v["results"].match(t)]
    found = sorted({int(v["results"].match(t).group(1)) for _, _, t in res_idx})
    if found[:6] != [1, 2, 3, 4, 5, 6]:
        chk.fail(f"Results subsections 4.1-4.6 incomplete: found {found}")
    for j, (i, lv, t) in enumerate(res_idx):
        end = next((k for k in range(i + 1, len(heads)) if heads[k][0] <= 2), len(heads))
        subs = [heads[k][1] for k in range(i + 1, end)]
        if not any(v["disc"].search(s) for s in subs):
            chk.fail(f"'{t[:60]}' has no Discussion-and-Conclusions sub-heading")
    # figures / tables captions and cross references (exclude List of Figures / List of Tables)
    fig_caps, tab_caps = [], []
    cap_idx = set()
    in_front_list = False
    lof_like = re.compile(r"^(List of (Figures|Tables)|สารบัญ(ภาพ|ตาราง)|Contents|สารบัญ)\b", re.I)
    for idx, b in enumerate(blocks):
        if b["kind"] != "p":
            continue
        if b["level"] >= 1:
            in_front_list = bool(lof_like.search(b["text"].strip()))
            continue
        st = (b.get("style") or "").lower()
        if in_front_list or "table of figures" in st or "toc" in st:
            cap_idx.add(idx)
            continue
        mf, mt = v["fig_cap"].match(b["text"]), v["tab_cap"].match(b["text"])
        if mf and "caption" in st:
            fig_caps.append(mf.group(1)); cap_idx.add(idx)
        if mt and "caption" in st:
            tab_caps.append(mt.group(1)); cap_idx.add(idx)
    body_txt = "\n".join(b["text"] for i, b in enumerate(blocks) if b["kind"] == "p" and i not in cap_idx and b["level"] < 0)
    fref = set(); tref = set()
    for m in v["fig_ref"].finditer(body_txt):
        fref.update(expand_refs(m.group(1)))
    for m in v["tab_ref"].finditer(body_txt):
        tref.update(expand_refs(m.group(1)))
    dup_f = [k for k, c in Counter(fig_caps).items() if c > 1]
    dup_t = [k for k, c in Counter(tab_caps).items() if c > 1]
    if dup_f or dup_t:
        chk.warn(f"duplicate caption numbers (may be List-of-Figures/Tables entries): figs {dup_f} tables {dup_t}")
    uf = sorted(set(fig_caps) - fref, key=lambda s: (len(s), s))
    ut = sorted(set(tab_caps) - tref, key=lambda s: (len(s), s))
    if uf:
        chk.fail(f"figures never referenced in body text: {uf}")
    if ut:
        chk.fail(f"tables never referenced in body text: {ut}")
    dangling_f = sorted(fref - set(fig_caps), key=lambda s: (len(s), s))
    dangling_t = sorted(tref - set(tab_caps), key=lambda s: (len(s), s))
    if dangling_f:
        chk.fail(f"text references to non-existent figures: {dangling_f}")
    if dangling_t:
        chk.fail(f"text references to non-existent tables: {dangling_t}")
    chk.info(f"captions: {len(set(fig_caps))} figures, {len(set(tab_caps))} tables")
    # md asset paths
    for p, cap, ln in md["figs"]:
        pp = Path(p) if Path(p).is_absolute() else ROOT / p
        if not pp.exists():
            chk.fail(f"md line {ln}: figure file missing {p}")
    for p, cap, cols, ln in md["tabs"]:
        pp = Path(p) if Path(p).is_absolute() else ROOT / p
        if not pp.exists():
            chk.fail(f"md line {ln}: table CSV missing {p}")
            continue
        if cols:
            try:
                hdr = next(csv.reader(open(pp, encoding="utf-8-sig")))
                bad = [c.strip() for c in cols.split(",") if c.strip() and c.strip() not in hdr]
                if bad:
                    chk.fail(f"md line {ln}: columns {bad} not in {pp.name}")
            except Exception as e:
                chk.warn(f"md line {ln}: cannot read {pp.name}: {e}")
    # counts
    ni, nt = dx["n_images"], dx["n_tables"]
    chk.info(f"embedded images: {ni} (blips {dx['n_blips']}); tables: {nt}")
    if ni < 12:
        chk.fail(f"only {ni} embedded images (< 12)")
    if nt < 14:
        chk.fail(f"only {nt} tables (< 14)")
    # word count (prose paragraphs, excluding references)
    prose = []
    in_refs = False
    for b in blocks:
        if b["kind"] == "p" and b["level"] >= 1:
            if v["refs_head"].search(b["text"]) and b["level"] <= 2:
                in_refs = True
            elif in_refs and b["level"] <= 1:
                in_refs = False
        if b["kind"] == "p" and not in_refs:
            prose.append(b["text"])
    ptxt = "\n".join(prose)
    if lang == "en":
        nw = len(re.findall(r"[A-Za-z][A-Za-z'\-]*", ptxt))
        chk.info(f"English prose word count (excl. references & tables): {nw}")
        if nw < 15000:
            chk.warn(f"word count {nw} below the 15,000-22,000 target")
    else:
        thai_chars = len(THAI_RE.findall(ptxt))
        latin_words = len(re.findall(r"[A-Za-z][A-Za-z'\-]*", ptxt))
        est = round(thai_chars / 5.5) + latin_words  # rough Thai word estimate
        chk.info(f"Thai prose: {thai_chars} Thai characters, {latin_words} Latin words; est. ~{est} words")
        if est < 12000:
            chk.warn(f"Thai length (~{est} est. words) looks short of full-depth parity")
    # placeholders + leftover broken single-* italics (excluding 2125*, 2150*, I*, 10**)
    txt_all = doc_plain_text(dx).replace(AUTHOR_PLACEHOLDER, "")
    ph = [(m.group(0), txt_all[max(0, m.start() - 30): m.end() + 30].replace("\n", " ")) for m in PLACEHOLDER_RE.finditer(txt_all)]
    broken_ital = [
        (m.group(0), txt_all[max(0, m.start() - 20): m.end() + 25].replace("\n", " "))
        for m in re.finditer(r"(?<![0-9*])\*[A-Za-z][A-Za-z0-9_]*|[A-Za-z]\*(?=\s*[=,(]|\s+[a-z])", txt_all)
        if m.group(0) != "I*"
    ]
    if ph:
        chk.fail(f"placeholder / leftover-markup tokens ({len(ph)}): {ph[:8]}")
    if broken_ital:
        chk.fail(f"corrupted inline-italic '*' tokens in docx ({len(broken_ital)}): {broken_ital[:8]}")
    if "Author Names / Corresponding Author" not in doc_plain_text(dx):
        chk.warn("author placeholder 'Author Names / Corresponding Author' not found on title page")
    if "Khon Kaen" not in doc_plain_text(dx) and "ขอนแก่น" not in doc_plain_text(dx):
        chk.fail("affiliation (Faculty of Medicine, Khon Kaen University) not found")
    # md placeholders
    mdtxt = md["text"].replace(AUTHOR_PLACEHOLDER, "")
    mph = re.findall(r"\b(TODO|TBD|FIXME|lorem)\b", mdtxt, re.I)
    if mph:
        chk.fail(f"md contains placeholder tokens: {Counter(mph)}")


def resolve_cs_font(run, para, doc):
    def rf(el):
        if el is None:
            return None
        rpr = el.find(w("rPr")) if el.tag != w("rPr") else el
        if rpr is None:
            return None
        f = rpr.find(w("rFonts"))
        return f

    f = rf(run._r)
    chain = []
    if f is not None:
        chain.append(("run", f))
    # character style of the run
    rpr = run._r.find(w("rPr"))
    if rpr is not None:
        rs = rpr.find(w("rStyle"))
        if rs is not None:
            st = doc.styles.element.get_by_id(rs.get(w("val")))
            while st is not None:
                ff = rf(st)
                if ff is not None:
                    chain.append(("rstyle", ff))
                bo = st.find(w("basedOn"))
                st = doc.styles.element.get_by_id(bo.get(w("val"))) if bo is not None else None
    st = para.style.element if para.style is not None else None
    while st is not None:
        ff = rf(st)
        if ff is not None:
            chain.append(("pstyle", ff))
        bo = st.find(w("basedOn"))
        st = doc.styles.element.get_by_id(bo.get(w("val"))) if bo is not None else None
    dd = doc.styles.element.find(w("docDefaults"))
    if dd is not None:
        rd = dd.find(w("rPrDefault"))
        if rd is not None:
            ff = rf(rd)
            if ff is not None:
                chain.append(("default", ff))
    cs = ea = None
    for _, ff in chain:
        if cs is None:
            cs = ff.get(w("cs")) or (("theme:" + ff.get(w("cstheme"))) if ff.get(w("cstheme")) else None)
        if ea is None:
            ea = ff.get(w("eastAsia")) or (("theme:" + ff.get(w("eastAsiaTheme"))) if ff.get(w("eastAsiaTheme")) else None)
    return cs, ea


def iter_all_paragraphs(doc):
    for p in doc.paragraphs:
        yield p
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs:
                    yield p
    for s in doc.sections:
        for part in (s.header, s.footer):
            try:
                for p in part.paragraphs:
                    yield p
            except Exception:
                pass


def check_integrity_fonts(lang, dx, chk: Check):
    path = DOCS[lang]["docx"]
    try:
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
            if bad:
                chk.fail(f"zip CRC error in member {bad}")
            names = z.namelist()
            for req in ("[Content_Types].xml", "word/document.xml", "word/styles.xml"):
                if req not in names:
                    chk.fail(f"docx missing {req}")
            from lxml import etree
            for n in names:
                if n.endswith(".xml") or n.endswith(".rels"):
                    try:
                        etree.fromstring(z.read(n))
                    except Exception as e:
                        chk.fail(f"XML parse error in {n}: {e}")
        import docx
        docx.Document(str(path))
        chk.info(f"zip CRC OK, all XML parts parse, python-docx re-open OK ({path.stat().st_size/1e6:.2f} MB)")
    except zipfile.BadZipFile as e:
        chk.fail(f"not a valid zip/docx: {e}")
        return
    doc = dx["doc"]
    total = ok = 0
    bad_fonts = Counter()
    ea_missing = 0
    for p in iter_all_paragraphs(doc):
        for r in p.runs:
            if not THAI_RE.search(r.text or ""):
                continue
            total += 1
            cs, ea = resolve_cs_font(r, p, doc)
            if cs and not cs.startswith("theme:") and cs.lower() in THAI_FONTS:
                ok += 1
            else:
                bad_fonts[cs or "<none>"] += 1
            if not ea:
                ea_missing += 1
    if lang == "th":
        if total == 0:
            chk.fail("no Thai-script runs found in TH docx")
        else:
            chk.info(f"Thai runs: {total}; Thai-capable cs font resolved on {ok} ({100*ok/total:.1f}%)")
            if ok < total:
                chk.fail(f"{total-ok} Thai runs without a Thai-capable complex-script (w:cs) font: {dict(bad_fonts.most_common(5))}")
            if ea_missing:
                chk.warn(f"{ea_missing} Thai runs have no eastAsia font set (cosmetic)")
        # lang tag
        dd = doc.styles.element.find(w("docDefaults"))
        langs = [l.get(w("bidi")) for l in doc.styles.element.iter(w("lang"))]
        if not any(l and l.lower().startswith("th") for l in langs):
            chk.warn("no w:lang bidi='th-TH' found in styles (Word may mis-proof Thai)")
    else:
        if total:
            chk.info(f"EN docx contains {total} Thai-script runs ({ok} with Thai-capable cs font)")
            if ok < total:
                chk.warn(f"{total-ok} Thai runs in EN docx without Thai-capable cs font")


AI_PHRASES_EN = [
    "delve", "delves", "delving", "tapestry", "testament", "it is worth noting", "it's worth noting",
    "in today's world", "plays a crucial role", "play a crucial role", "in conclusion,", "in summary,",
    "navigate the complexities", "ever-evolving", "ever-changing", "landscape of", "realm of",
    "pivotal", "paramount", "underscore", "underscores", "showcase", "showcases", "seamless", "seamlessly",
    "cutting-edge", "groundbreaking", "game-changer", "unlock the", "harness the power", "a myriad of",
    "multifaceted", "intricate interplay", "shed light", "sheds light", "holistic", "embark", "beacon",
    "meticulous", "meticulously", "noteworthy", "it is important to note", "crucial", "vital role",
]
HARD_EN = {"delve", "delves", "delving", "tapestry", "testament", "it is worth noting", "it's worth noting",
           "in today's world", "plays a crucial role", "play a crucial role", "in conclusion,",
           "navigate the complexities", "harness the power", "game-changer", "it is important to note"}
STARTERS_EN = ["Furthermore", "Moreover", "Additionally", "Notably", "Importantly", "Overall", "Interestingly", "Crucially"]
AI_PHRASES_TH = ["นอกจากนี้", "อย่างไรก็ตาม", "ดังนั้น", "ทั้งนี้", "กล่าวโดยสรุป", "โดยสรุป", "สิ่งสำคัญที่ควรทราบ",
                 "เป็นที่น่าสังเกตว่า", "มีบทบาทสำคัญอย่างยิ่ง", "บทบาทสำคัญ", "ในยุคปัจจุบัน", "ในโลกปัจจุบัน",
                 "อย่างไร้รอยต่อ", "ปลดล็อก", "ก้าวล้ำ", "พลิกโฉม", "ครอบคลุมรอบด้าน"]
STARTER_LIMIT = 6


def check_style(lang, dx, chk: Check):
    v = VOCAB[lang]
    prose = []
    in_refs = False
    for b in dx["blocks"]:
        if b["kind"] == "p" and b["level"] >= 1:
            if v["refs_head"].search(b["text"]) and b["level"] <= 2:
                in_refs = True
            elif in_refs and b["level"] <= 1:
                in_refs = False
        if b["kind"] == "p" and not in_refs and b["level"] < 0:
            prose.append(b["text"])
    txt = "\n".join(prose)
    low = txt.lower()
    if lang == "en":
        counts = {ph: len(re.findall(r"(?<![a-z])" + re.escape(ph) + r"(?![a-z])", low)) for ph in AI_PHRASES_EN}
        counts = {k: c for k, c in counts.items() if c}
        chk.info(f"AI-style phrase counts: {counts or 'none'}")
        hard = {k: c for k, c in counts.items() if k in HARD_EN}
        if hard:
            chk.fail(f"banned filler phrases present: {hard}")
        soft = {k: c for k, c in counts.items() if k not in HARD_EN and c >= 4}
        if soft:
            chk.warn(f"over-used stock words (>=4): {soft}")
        sents = re.split(r"(?<=[.!?])\s+|\n", txt)
        st = Counter()
        for s in sents:
            m = re.match(r"^\W*([A-Z][a-z]+)\b,?", s)
            if m and m.group(1) in STARTERS_EN:
                st[m.group(1)] += 1
        chk.info(f"sentence-initial connectives: {dict(st) or 'none'}")
        over = {k: c for k, c in st.items() if c > STARTER_LIMIT}
        if over:
            chk.warn(f"sentence-initial connectives above {STARTER_LIMIT}: {over}")
        bullets = sum(1 for b in dx["blocks"] if b["kind"] == "p" and "List" in (b.get("style") or ""))
        chk.info(f"list-style paragraphs: {bullets}")
        lens = [len(s.split()) for s in sents if len(s.split()) > 3]
        if lens:
            import statistics
            chk.info(f"sentence length: mean {statistics.mean(lens):.1f} words, sd {statistics.pstdev(lens):.1f}, n={len(lens)}")
        em = txt.count("—")
        chk.info(f"em-dashes: {em}")
        if lens and em > len(lens) * 0.15:
            chk.warn(f"heavy em-dash use ({em}) – a recognisable machine-prose tic")
    else:
        # ignore technical term 'ปลดล็อกเฉพาะจุด (surgical POI unlock)'
        txt_no_tech = re.sub(r"ปลดล็อกเฉพาะจุด\s*\(surgical POI unlock\)", "", txt, flags=re.I)
        counts = {ph: txt_no_tech.count(ph) for ph in AI_PHRASES_TH}
        counts = {k: c for k, c in counts.items() if c}
        chk.info(f"Thai stock-phrase counts: {counts or 'none'}")
        hard = {k: c for k, c in counts.items() if k in ("ในยุคปัจจุบัน", "ในโลกปัจจุบัน", "อย่างไร้รอยต่อ", "ปลดล็อก", "พลิกโฉม", "สิ่งสำคัญที่ควรทราบ")}
        if hard:
            chk.fail(f"filler phrases present: {hard}")
        starts = Counter()
        for para in prose:
            for s in re.split(r"\s{1,}|\n", para):
                for ph in ("นอกจากนี้", "อย่างไรก็ตาม", "ทั้งนี้", "ดังนั้น"):
                    if s.startswith(ph):
                        starts[ph] += 1
        chk.info(f"clause-initial connectives: {dict(starts) or 'none'}")
        over = {k: c for k, c in starts.items() if c > 3 * STARTER_LIMIT}
        if over:
            chk.warn(f"clause-initial connectives heavily repeated: {over}")
        en_left = re.findall(r"\b(the|and|of|with|which|that)\b", txt)
        if len(en_left) > 60:
            chk.warn(f"{len(en_left)} English function words in Thai prose – untranslated passages?")


# ---------------------------------------------------------------------------------------
def run(lang: str, refs, pool, reg_chk) -> list[Check]:
    md_path, dx_path = DOCS[lang]["md"], DOCS[lang]["docx"]
    checks = []
    pre = Check("C0", "inputs present")
    checks.append(pre)
    if not md_path.exists():
        pre.fail(f"missing {md_path}")
    if not dx_path.exists():
        pre.fail(f"missing {dx_path}")
    if pre.status == FAIL:
        return checks
    pre.info(f"md {md_path.name} ({md_path.stat().st_size/1e3:.0f} kB, modified {__import__('datetime').datetime.fromtimestamp(md_path.stat().st_mtime):%Y-%m-%d %H:%M}); "
             f"docx {dx_path.name} ({dx_path.stat().st_size/1e6:.2f} MB, modified {__import__('datetime').datetime.fromtimestamp(dx_path.stat().st_mtime):%Y-%m-%d %H:%M})")
    if dx_path.stat().st_mtime < md_path.stat().st_mtime:
        pre.warn("docx is older than its content md – rebuild needed")
    md = parse_md(md_path)
    lang_fm = md["fm"].get("language", "").split()[0] if md["fm"].get("language") else ""
    if lang_fm != lang:
        pre.warn(f"front matter language='{md['fm'].get('language')}' expected '{lang}'")
    try:
        dx = parse_docx(dx_path)
    except Exception as e:
        pre.fail(f"python-docx cannot open docx: {e}")
        return checks
    steps = [
        ("C1", "Citations & reference list", lambda c: check_citations(lang, md, dx, refs, c)),
        ("C2", "Reference registry completeness", None),
        ("C3", "Numeric traceability", lambda c: check_numbers(lang, md, dx, pool, c)),
        ("C4", "Decadal Bithynia coverage (4.5)", lambda c: check_decades(lang, md, dx, c)),
        ("C5", "Forbidden CASCAP / Project 84 content", lambda c: check_forbidden(lang, md, dx, c)),
        ("C6", "Structure, cross-refs, counts, placeholders", lambda c: check_structure(lang, md, dx, c)),
        ("C7", "DOCX integrity & Thai fonts", lambda c: check_integrity_fonts(lang, dx, c)),
        ("C8", "AI-style phrase scan", lambda c: check_style(lang, dx, c)),
    ]
    for cid, title, fn in steps:
        if fn is None:
            checks.append(reg_chk)
            continue
        c = Check(cid, title)
        try:
            fn(c)
        except Exception as e:  # never crash the whole run
            import traceback
            c.fail(f"checker crashed: {e!r}")
            c.info(traceback.format_exc(limit=3))
        checks.append(c)
    return checks


def render(results: dict) -> str:
    import datetime
    out = [f"## Automated checks (verify_full_report.py, run {datetime.datetime.now():%Y-%m-%d %H:%M})", ""]
    out.append("| Check | " + " | ".join(l.upper() for l in results) + " |")
    out.append("|---|" + "---|" * len(results))
    ids = OrderedDict()
    for l, chks in results.items():
        for c in chks:
            ids.setdefault(c.cid, c.title)
    for cid, title in ids.items():
        row = [f"{cid} {title}"]
        for l, chks in results.items():
            st = next((c.status for c in chks if c.cid == cid), "n/a")
            row.append(st)
        out.append("| " + " | ".join(row) + " |")
    out.append("")
    for l, chks in results.items():
        out.append(f"### {l.upper()} details")
        out.append("")
        for c in chks:
            out.append(f"**{c.cid} {c.title}: {c.status}**")
            out.append("")
            if c.lines:
                out.append("```text")
                out.extend(c.lines)
                out.append("```")
                out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "th", "both"], default="both")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    langs = ["en", "th"] if a.lang == "both" else [a.lang]
    reg = Check("C2", "Reference registry completeness")
    refs = load_refs(reg)
    if refs:
        check_registry(refs, reg)
    pc = Check("C3p", "value pool")
    pool = build_pool(pc)
    results = OrderedDict()
    for l in langs:
        results[l] = run(l, refs, pool, reg)
    md = render(results)
    if pc.lines:
        md += "\n\n<details><summary>value-pool notes</summary>\n\n```text\n" + "\n".join(pc.lines) + "\n```\n</details>\n"
    sys.stdout.reconfigure(encoding="utf-8")
    print(md)
    if not a.no_write:
        manual = "<!-- MANUAL START -->\n## Manual review findings\n\n(none yet)\n<!-- MANUAL END -->"
        if REPORT_MD.exists():
            old = REPORT_MD.read_text(encoding="utf-8")
            m = re.search(r"<!-- MANUAL START -->.*?<!-- MANUAL END -->", old, re.S)
            if m:
                manual = m.group(0)
        head = "# OV-GeoAI-v3 Full Research Report — Verification Report\n\nOwner: report-verifier. Automated section regenerated by `src/reports/verify_full_report.py`; manual section preserved.\n\n"
        REPORT_MD.write_text(head + manual + "\n\n" + md + "\n", encoding="utf-8")
    worst = max((c.status for chks in results.values() for c in chks), key=lambda s: {PASS: 0, INFO: 0, WARN: 1, FAIL: 2}[s], default=PASS)
    sys.exit(2 if worst == FAIL else 0)


if __name__ == "__main__":
    main()
