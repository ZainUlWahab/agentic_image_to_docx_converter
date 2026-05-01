"""
DOCX builder tool — combines OCR markdown text with layout-derived styles
into a python-docx document. Same logic family as Phase 1 but uses Phase 2's
LayoutAnalysis dataclass.
"""
from __future__ import annotations

import io
import re
from collections import Counter
from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence, Tuple

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

from src.tools.layout_tool import LayoutAnalysis


def _docx_alignment(name: str) -> int:
    if name == "center":
        return WD_ALIGN_PARAGRAPH.CENTER
    if name == "right":
        return WD_ALIGN_PARAGRAPH.RIGHT
    return WD_ALIGN_PARAGRAPH.LEFT


def _normalize_lines(text: str) -> List[str]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return [ln.rstrip() for ln in text.split("\n")]


def _join_wrapped(lines: List[str]) -> str:
    out = ""
    for ln in lines:
        if not out:
            out = ln
            continue
        out = out[:-1] + ln if out.endswith("-") else out + " " + ln
    return out.strip()


def _maj_bool(vals: List[bool]) -> bool:
    return bool(vals) and sum(vals) >= len(vals) / 2


def _maj_align(vals: List[str]) -> str:
    return Counter(vals).most_common(1)[0][0] if vals else "left"


MarkdownBlockType = Literal["paragraph", "heading", "ulist", "olist", "code", "table"]


@dataclass(frozen=True)
class MarkdownInline:
    text: str
    bold: bool = False
    italic: bool = False
    code: bool = False


@dataclass(frozen=True)
class MarkdownBlock:
    type: MarkdownBlockType
    source_line_idxs: List[int]
    text: str = ""
    items: Optional[List[str]] = None
    table: Optional[List[List[str]]] = None
    level: int = 0


def _parse_inline(text: str) -> List[MarkdownInline]:
    def parse_seg(seg: str, b: bool = False, it: bool = False) -> List[MarkdownInline]:
        out: List[MarkdownInline] = []
        i = 0
        while i < len(seg):
            if seg[i] == "`":
                j = seg.find("`", i + 1)
                if j != -1:
                    if seg[i + 1:j]:
                        out.append(MarkdownInline(seg[i + 1:j], b, it, code=True))
                    i = j + 1
                    continue
            if seg[i] == "[":
                close = seg.find("]", i + 1)
                if close != -1 and close + 1 < len(seg) and seg[close + 1] == "(":
                    end = seg.find(")", close + 2)
                    if end != -1:
                        label = seg[i + 1:close]
                        url = seg[close + 2:end]
                        rendered = label if not url else f"{label} ({url})"
                        if rendered:
                            out.append(MarkdownInline(rendered, b, it))
                        i = end + 1
                        continue
            for marker, mb, mi in (("***", True, True), ("___", True, True),
                                   ("**", True, False), ("__", True, False),
                                   ("*", False, True), ("_", False, True)):
                if seg.startswith(marker, i):
                    j = seg.find(marker, i + len(marker))
                    if j != -1:
                        out.extend(parse_seg(seg[i + len(marker):j], b or mb, it or mi))
                        i = j + len(marker)
                        break
            else:
                nxt = len(seg)
                for ch in ("`", "[", "*", "_"):
                    k = seg.find(ch, i + 1)
                    if k != -1:
                        nxt = min(nxt, k)
                out.append(MarkdownInline(seg[i:nxt], b, it))
                i = nxt
                continue
        return [t for t in out if t.text]

    if not any(c in text for c in ("`", "[", "*", "_")):
        return [MarkdownInline(text=text)]
    return parse_seg(text)


def _parse_blocks(lines: List[str]) -> List[MarkdownBlock]:
    blocks: List[MarkdownBlock] = []
    i, n = 0, len(lines)
    heading_re = re.compile(r"^(#{1,6})\s+(.*)$")
    ul_re = re.compile(r"^\s*[-*+]\s+(.*)$")
    ol_re = re.compile(r"^\s*(\d+)\.\s+(.*)$")
    sep_re = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")

    def is_blank(s: str) -> bool: return s.strip() == ""
    def is_table_row(s: str) -> bool: return s.count("|") >= 2

    def split_row(s: str) -> List[str]:
        parts = [p.strip() for p in s.strip().strip("|").split("|")]
        while parts and parts[0] == "": parts = parts[1:]
        while parts and parts[-1] == "": parts = parts[:-1]
        return parts

    while i < n:
        ln = lines[i]
        if is_blank(ln):
            i += 1
            continue
        if is_table_row(ln):
            start = i
            rows_lines, idxs = [], []
            while i < n and not is_blank(lines[i]) and is_table_row(lines[i]):
                rows_lines.append(lines[i]); idxs.append(i); i += 1
            if len(rows_lines) >= 2:
                rows = []
                for raw in rows_lines:
                    if sep_re.match(raw.strip()): continue
                    cells = split_row(raw)
                    if cells: rows.append(cells)
                if rows and max(len(r) for r in rows) >= 2:
                    blocks.append(MarkdownBlock(type="table", source_line_idxs=idxs, table=rows))
                    continue
            i = start
        if ln.strip().startswith("```"):
            start = i; i += 1; code = []
            while i < n and not lines[i].strip().startswith("```"):
                code.append(lines[i]); i += 1
            if i < n: i += 1
            blocks.append(MarkdownBlock(type="code", source_line_idxs=list(range(start, i)),
                                         text="\n".join(code).rstrip("\n")))
            continue
        m = heading_re.match(ln.strip())
        if m:
            blocks.append(MarkdownBlock(type="heading", source_line_idxs=[i],
                                         text=m.group(2).strip(), level=len(m.group(1))))
            i += 1; continue
        mu, mo = ul_re.match(ln), ol_re.match(ln)
        if mu or mo:
            kind: MarkdownBlockType = "ulist" if mu else "olist"
            items, idxs = [], []
            while i < n:
                ln2 = lines[i]
                if is_blank(ln2): break
                m2 = ul_re.match(ln2) if kind == "ulist" else ol_re.match(ln2)
                if not m2: break
                items.append((m2.group(1) if kind == "ulist" else m2.group(2)).strip())
                idxs.append(i); i += 1
            blocks.append(MarkdownBlock(type=kind, source_line_idxs=idxs, items=items))
            continue
        para_lines, idxs = [], []
        while i < n and not is_blank(lines[i]):
            if lines[i].strip().startswith("```"): break
            if heading_re.match(lines[i].strip()): break
            if ul_re.match(lines[i]) or ol_re.match(lines[i]): break
            para_lines.append(lines[i].strip()); idxs.append(i); i += 1
        blocks.append(MarkdownBlock(type="paragraph", source_line_idxs=idxs,
                                     text=_join_wrapped(para_lines)))
    return blocks


def _line_to_layout_idx(text_lines: List[str], layout: LayoutAnalysis) -> List[Optional[int]]:
    non_empty = [i for i, ln in enumerate(text_lines) if ln.strip() != ""]
    out: List[Optional[int]] = [None] * len(text_lines)
    if len(non_empty) == len(layout.lines):
        for k, pos in enumerate(non_empty):
            out[pos] = k
        return out
    m = min(len(non_empty), len(layout.lines))
    for k in range(m):
        out[non_empty[k]] = k
    return out


def _styles_for(idxs: Sequence[int], mapping: Sequence[Optional[int]],
                layout: LayoutAnalysis) -> Tuple[str, bool, bool]:
    aligns, bolds, italics = [], [], []
    for ti in idxs:
        if 0 <= ti < len(mapping):
            li = mapping[ti]
            if li is not None and li < len(layout.lines):
                s = layout.lines[li].style
                aligns.append(s.alignment); bolds.append(s.bold); italics.append(s.italic)
    return _maj_align(aligns), _maj_bool(bolds), _maj_bool(italics)


def _add_runs(para, text: str, db: bool, di: bool) -> None:
    apply = (db or di) and not (re.search(r"(\*\*|__|\*|_)", text) or "`" in text)
    for tok in _parse_inline(text):
        run = para.add_run(tok.text)
        if tok.bold: run.bold = True
        elif apply and db: run.bold = True
        if tok.italic: run.italic = True
        elif apply and di: run.italic = True
        if tok.code:
            run.font.name = "Consolas"
            run.font.size = Pt(10)


def build_docx(title: str, ocr_text: str, layout: LayoutAnalysis) -> bytes:
    """Build a .docx (as bytes) by combining OCR markdown with layout-derived line styles."""
    doc = Document()
    if title.strip():
        doc.add_heading(title.strip(), level=1)
    text_lines = _normalize_lines(ocr_text)
    mapping = _line_to_layout_idx(text_lines, layout)
    blocks = _parse_blocks(text_lines)

    for blk in blocks:
        align, db, di = _styles_for(blk.source_line_idxs, mapping, layout)
        if blk.type == "table" and blk.table:
            cols = max(len(r) for r in blk.table)
            t = doc.add_table(rows=len(blk.table), cols=cols)
            t.style = "Table Grid"
            for r, row in enumerate(blk.table):
                for c in range(cols):
                    cell = t.cell(r, c); cell.text = ""
                    p = cell.paragraphs[0]; p.alignment = _docx_alignment(align)
                    _add_runs(p, row[c] if c < len(row) else "", db, di)
            continue
        if blk.type == "heading":
            p = doc.add_heading(blk.text.strip(), level=max(1, min(6, blk.level or 1)))
            p.alignment = _docx_alignment(align)
            continue
        if blk.type in ("ulist", "olist") and blk.items:
            style = "List Bullet" if blk.type == "ulist" else "List Number"
            for item in blk.items:
                p = doc.add_paragraph(style=style)
                p.alignment = _docx_alignment(align)
                _add_runs(p, item, db, di)
            continue
        if blk.type == "code":
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(blk.text); r.font.name = "Consolas"; r.font.size = Pt(10)
            continue
        p = doc.add_paragraph(); p.alignment = _docx_alignment(align)
        _add_runs(p, blk.text, db, di)

    buf = io.BytesIO(); doc.save(buf)
    return buf.getvalue()
