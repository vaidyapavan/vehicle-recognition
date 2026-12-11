"""A report as a list of blocks, written out as a Word file and as a PDF."""
from __future__ import annotations

import base64
import html
import io
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FONTS = ROOT / "src/ui/static/fonts"
TEAL, INK, MUTED, LINE, TINT, CREAM = "0B7573", "122B2C", "4B6263", "D3DEDD", "E0F0EF", "FFF6E0"


class ReportError(RuntimeError):
    pass


@dataclass
class Block:
    kind: str           # heading, text, note, table, picture, bullets, break
    data: dict


@dataclass
class Report:
    title: str
    facts: list[tuple[str, str]]        # shown under the title
    notice: str = ""                    # a warning that applies to the whole report
    blocks: list[Block] = field(default_factory=list)

    def heading(self, text: str, level: int = 1) -> None:
        self.blocks.append(Block("heading", {"text": text, "level": level}))

    def text(self, *sentences: str) -> None:
        if body := " ".join(x for x in sentences if x):
            self.blocks.append(Block("text", {"text": body}))

    def note(self, text: str) -> None:
        self.blocks.append(Block("note", {"text": text}))

    def bullets(self, items: list[str]) -> None:
        self.blocks.append(Block("bullets", {"items": items}))

    def table(self, head: list[str], rows: list[list], numbers: tuple[int, ...] = (), widths: tuple[float, ...] = ()) -> None:
        """`numbers` are the columns to align right. `widths` are the columns' shares of the page."""
        self.blocks.append(Block("table", {"head": head, "rows": [[str(c) for c in r] for r in rows], "numbers": numbers, "widths": widths}))

    def pictures(self, items: list[tuple[bytes, str]], per_row: int = 3) -> None:
        """Photos with captions, side by side. Each is a JPEG or PNG."""
        for i in range(0, len(items), per_row):
            self.blocks.append(Block("pictures", {"items": items[i:i + per_row], "per_row": per_row}))

    def chart(self, png: bytes, text: str) -> None:
        """`text` says what the chart shows, for people who cannot see it."""
        self.blocks.append(Block("chart", {"png": png, "text": text}))

    def page(self) -> None:
        self.blocks.append(Block("break", {}))

    def save(self, path: Path) -> list[Path]:
        """Write `path`.docx and `path`.pdf."""
        path.parent.mkdir(parents=True, exist_ok=True)
        files = [path.with_name(path.name + ext) for ext in (".docx", ".pdf")]
        _docx(self, files[0])
        _pdf(self, files[1])
        return files


# ---------------------------------------------------------------- Word

def _docx(r: Report, path: Path) -> None:
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2)
    sec.top_margin = sec.bottom_margin = Cm(1.9)
    width = 17.0
    base = doc.styles["Normal"]
    base.font.name, base.font.size, base.font.color.rgb = "Calibri", Pt(10.5), RGBColor.from_string(INK)
    base.paragraph_format.space_after = Pt(6)
    for name, size, before in (("Title", 24, 0), ("Heading 1", 16, 16), ("Heading 2", 12.5, 12)):
        st = doc.styles[name]
        st.font.name, st.font.size, st.font.bold = "Calibri", Pt(size), True
        st.font.color.rgb = RGBColor.from_string(INK if name == "Title" else TEAL)
        st.element.rPr.rFonts.set(qn("w:asciiTheme"), "")
        for a in ("w:asciiTheme", "w:hAnsiTheme"):
            st.element.rPr.rFonts.attrib.pop(qn(a), None)
        st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(4)
    if (border := doc.styles["Title"].element.pPr.find(qn("w:pBdr"))) is not None:
        doc.styles["Title"].element.pPr.remove(border)

    def shade(cell, colour: str) -> None:
        el = OxmlElement("w:shd")
        for k, v in (("val", "clear"), ("color", "auto"), ("fill", colour)):
            el.set(qn(f"w:{k}"), v)
        cell._tc.get_or_add_tcPr().append(el)

    def grid(rows: int, cols: int, lines: bool):
        t = doc.add_table(rows, cols)
        t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
        if lines:
            el = OxmlElement("w:tblBorders")
            for side in ("top", "bottom", "insideH"):
                b = OxmlElement(f"w:{side}")
                for k, v in (("val", "single"), ("sz", "4"), ("color", LINE)):
                    b.set(qn(f"w:{k}"), v)
                el.append(b)
            t._tbl.tblPr.append(el)
        return t

    def boxed(text: str) -> None:
        t = grid(1, 1, False)
        shade(t.cell(0, 0), CREAM)
        t.cell(0, 0).paragraphs[0].add_run(text).bold = True
        doc.add_paragraph().paragraph_format.space_after = Pt(0)

    doc.core_properties.title, doc.core_properties.author = r.title, ""
    doc.add_paragraph(r.title, style="Title")
    for k, v in r.facts:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(f"{k}: ")
        run.font.color.rgb = RGBColor.from_string(MUTED)
        p.add_run(v)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    if r.notice:
        boxed(r.notice)
    for b in r.blocks:
        d = b.data
        if b.kind == "heading":
            doc.add_heading(d["text"], d["level"])
        elif b.kind == "text":
            doc.add_paragraph(d["text"])
        elif b.kind == "note":
            boxed(d["text"])
        elif b.kind == "bullets":
            for x in d["items"]:
                doc.add_paragraph(x, style="List Bullet").paragraph_format.space_after = Pt(3)
        elif b.kind == "break":
            doc.add_page_break()
        elif b.kind == "table":
            n = len(d["head"])
            share = d["widths"] or (1,) * n
            t = grid(1 + len(d["rows"]), n, True)
            repeat = OxmlElement("w:tblHeader")
            repeat.set(qn("w:val"), "true")
            t.rows[0]._tr.get_or_add_trPr().append(repeat)
            for y, row in enumerate([d["head"], *d["rows"]]):
                cant = OxmlElement("w:cantSplit")
                t.rows[y]._tr.get_or_add_trPr().append(cant)
                for x, v in enumerate(row):
                    cell = t.cell(y, x)
                    cell.width = Cm(width * share[x] / sum(share))
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_after = p.paragraph_format.space_before = Pt(2)
                    run = p.add_run(v)
                    run.font.size, run.bold = Pt(9.5), y == 0
                    if x in d["numbers"]:
                        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                    if y == 0:
                        shade(cell, TINT)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
        elif b.kind == "chart":
            doc.add_picture(io.BytesIO(d["png"]), width=Cm(width))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            doc.inline_shapes[-1]._inline.docPr.set("descr", d["text"])
        elif b.kind == "pictures":
            t = grid(1, d["per_row"], False)
            for x, (data, caption) in enumerate(d["items"]):
                cell = t.cell(0, x)
                cell.width = Cm(width / d["per_row"])
                cell.paragraphs[0].add_run().add_picture(io.BytesIO(data), width=Cm(width / d["per_row"] - 0.5))
                p = cell.add_paragraph()
                p.add_run(caption).font.size = Pt(9)
    # Page number at the foot of each page
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = p.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        el = OxmlElement("w:fldChar" if kind else "w:instrText")
        if kind:
            el.set(qn("w:fldCharType"), kind)
        else:
            el.text = text
        run._r.append(el)
    doc.save(path)


# ---------------------------------------------------------------- PDF

def _uri(data: bytes) -> str:
    kind = "png" if data.startswith(b"\x89PNG") else "jpeg"
    return f"data:image/{kind};base64,{base64.b64encode(data).decode()}"


def _html(r: Report) -> str:
    e, out = html.escape, []
    for b in r.blocks:
        d = b.data
        if b.kind == "heading":
            out.append(f"<h{d['level'] + 1}>{e(d['text'])}</h{d['level'] + 1}>")
        elif b.kind == "text":
            out.append(f"<p>{e(d['text'])}</p>")
        elif b.kind == "note":
            out.append(f"<p class=box>{e(d['text'])}</p>")
        elif b.kind == "bullets":
            out.append("<ul>" + "".join(f"<li>{e(x)}</li>" for x in d["items"]) + "</ul>")
        elif b.kind == "break":
            out.append("<div class=break></div>")
        elif b.kind == "table":
            share = d["widths"] or (1,) * len(d["head"])
            cols = "".join(f"<col style='width:{100 * w / sum(share):.2f}%'>" for w in share)
            cls = lambda x: " class=r" if x in d["numbers"] else ""
            head = "".join(f"<th{cls(x)}>{e(v)}</th>" for x, v in enumerate(d["head"]))
            rows = "".join("<tr>" + "".join(f"<td{cls(x)}>{e(v)}</td>" for x, v in enumerate(row)) + "</tr>" for row in d["rows"])
            out.append(f"<table><colgroup>{cols}</colgroup><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>")
        elif b.kind == "chart":
            out.append(f"<img class=chart src='{_uri(d['png'])}' alt='{e(d['text'], quote=True)}'>")
        elif b.kind == "pictures":
            cells = "".join(f"<figure><img src='{_uri(data)}' alt=''><figcaption>{e(c)}</figcaption></figure>" for data, c in d["items"])
            out.append(f"<div class=pics style='grid-template-columns:repeat({d['per_row']},1fr)'>{cells}</div>")
    face = "".join(f"@font-face{{font-family:Barlow;font-weight:{w};src:url(data:font/woff;base64,{base64.b64encode((FONTS / f).read_bytes()).decode()})}}"
                   for w, f in ((400, "Barlow-Regular.woff"), (600, "Barlow-SemiBold.woff")))
    facts = "".join(f"<div><span>{e(k)}:</span> {e(v)}</div>" for k, v in r.facts)
    notice = f"<p class=box>{e(r.notice)}</p>" if r.notice else ""
    return f"""<!doctype html><html lang=en><meta charset=utf-8><title>{e(r.title)}</title><style>{face}
@page {{ size: A4; margin: 18mm 20mm 20mm; @bottom-right {{ content: counter(page) " of " counter(pages); font: 9pt Barlow; color: #{MUTED}; }} }}
* {{ box-sizing: border-box; -webkit-print-color-adjust: exact; }}
body {{ font: 10.5pt/1.45 Barlow, sans-serif; color: #{INK}; margin: 0; }}
h1 {{ font-size: 25pt; line-height: 1.15; margin: 0 0 3mm; padding-top: 4mm; border-top: 1.6mm solid #ffc629; }}
h2 {{ font-size: 16pt; color: #{TEAL}; margin: 9mm 0 2.5mm; break-after: avoid; }} h3 {{ font-size: 12pt; color: #{TEAL}; margin: 6mm 0 2mm; break-after: avoid; }}
h1, h2, h3, th, b {{ font-weight: 600; }} p {{ margin: 0 0 3mm; }} ul {{ margin: 0 0 3mm; padding-left: 5mm; }} li {{ margin-bottom: 1mm; }}
.facts {{ margin-bottom: 5mm; }} .facts span {{ color: #{MUTED}; }} .box {{ background: #{CREAM}; border-left: 1.2mm solid #ffc629; padding: 2.5mm 3.5mm; font-weight: 600; }}
table {{ width: 100%; border-collapse: collapse; margin: 1mm 0 5mm; font-size: 9.5pt; table-layout: fixed; }} th {{ background: #{TINT}; text-align: left; }} th, td {{ padding: 1.6mm 2mm; border-bottom: .25mm solid #{LINE}; vertical-align: top; overflow-wrap: anywhere; }} thead {{ display: table-header-group; }} tr {{ break-inside: avoid; }}
.r {{ text-align: right; font-variant-numeric: tabular-nums; }} .chart {{ width: 100%; margin: 1mm 0 4mm; break-inside: avoid; }}
.pics {{ display: grid; gap: 4mm; margin-bottom: 4mm; break-inside: avoid; }} figure {{ margin: 0; }} figure img {{ width: 100%; }} figcaption {{ font-size: 9pt; margin-top: 1mm; }} .break {{ break-after: page; }}
</style><h1>{e(r.title)}</h1><div class=facts>{facts}</div>{notice}{''.join(out)}</html>"""


def _pdf(r: Report, path: Path) -> None:
    chrome = next(filter(None, map(shutil.which, ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"))), None)
    if chrome is None:
        raise ReportError("The PDF could not be made because Google Chrome is not installed. The Word file is ready.")
    with tempfile.TemporaryDirectory(prefix="vrs_pdf_") as tmp:
        page, out = Path(tmp) / "report.html", Path(tmp) / "report.pdf"
        page.write_text(_html(r), encoding="utf-8")
        try:
            run = subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-first-run", "--disable-extensions", f"--user-data-dir={tmp}/profile",
                                  "--no-pdf-header-footer", f"--print-to-pdf={out}", page.as_uri()], capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired as e:
            raise ReportError("Making the PDF took too long. The Word file is ready.") from e
        if not out.is_file():
            raise ReportError(f"The PDF could not be made. The Word file is ready. {run.stderr.strip()[-200:]}")
        shutil.move(out, path)
