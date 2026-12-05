"""Print files for the A1 poster: the design with a white margin for tape, in RGB and in CMYK.

Copy of scripts/poster_print.py for poster_html_v2/, same settings; only the paths differ.

    python -I poster_html_v2/poster_print.py                  # 15 mm margin at the sides
    python -I poster_html_v2/poster_print.py --margin-mm 10

Reads poster_preview.pdf (render.py's render of poster.html) and writes

    poster_print.pdf       the same A1 page with the design scaled down uniformly and centred, so a white
                                       margin of --margin-mm runs along both sides and about 1.4 times that along the
                                       top and bottom (a scaled A-series page keeps its 1:sqrt(2) shape);
    poster_print_cmyk.pdf  the same file converted to CMYK by Ghostscript with its default profiles, for a
                                       print shop that asks for CMYK. Images are neither downsampled nor recompressed.

Nothing is redrawn: text and drawings stay vector, and images keep their pixels, so their print resolution rises by
1/scale. Ghostscript (tested: 9.25) rewrites the Type 3 fonts Chromium uses for the Gama fonts with a placeholder
/FontBBox [0 0 1 -1]; the PDF specification requires a Type 3 font box to be accurate or all zeros, so the script sets
it to the union of the glyph boxes (poppler otherwise warns "Bad bounding box in Type 3 glyph"). Needs pypdf, and
Ghostscript (gswin64c, gs or MiKTeX's mgs) for the CMYK copy; without Ghostscript only the RGB file is written.
"""
import argparse
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile

from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import ArrayObject, DictionaryObject, FloatObject, IndirectObject, NameObject

ROOT = os.path.dirname(os.path.abspath(__file__))
POSTER = ROOT
SRC = os.path.join(POSTER, "poster_preview.pdf")
OUT_RGB = os.path.join(POSTER, "poster_print.pdf")
OUT_CMYK = os.path.join(POSTER, "poster_print_cmyk.pdf")
PT_PER_MM = 72 / 25.4


def add_margin(src, dst, margin_mm):
    """Scale the single page about its centre so the side margins are margin_mm; return (scale, top margin in mm)."""
    reader = PdfReader(src)
    if len(reader.pages) != 1:
        sys.exit(f"{src}: expected 1 page, found {len(reader.pages)}")
    page = reader.pages[0]
    box = page.mediabox
    if float(box.left) != 0 or float(box.bottom) != 0:
        sys.exit(f"{src}: the media box does not start at the origin: {box}")
    w, h = float(box.width), float(box.height)
    scale = (w - 2 * margin_mm * PT_PER_MM) / w
    dx, dy = (w - scale * w) / 2, (h - scale * h) / 2
    page.add_transformation(Transformation().scale(scale, scale).translate(dx, dy))
    writer = PdfWriter()
    writer.add_page(page).compress_content_streams()
    if reader.metadata:
        writer.add_metadata({k: v for k, v in reader.metadata.items() if isinstance(v, str) and k != "/Producer"})
    with open(dst, "wb") as f:
        writer.write(f)
    return scale, dy / PT_PER_MM


def find_ghostscript():
    for name in ("gswin64c", "gswin32c", "gs", "mgs"):
        path = shutil.which(name)
        if path:
            return path
    return None


NUM = rb"([-+]?(?:\d+\.?\d*|\.\d+))"
D1 = re.compile(rb"\s+".join([NUM] * 6) + rb"\s+d1")


def fix_type3_font_boxes(writer):
    """Set /FontBBox of every Type 3 font reachable from the pages to the union of its glyphs' d1 boxes."""
    seen, fixed = set(), 0

    def visit(obj):
        nonlocal fixed
        if isinstance(obj, IndirectObject):
            if (obj.idnum, obj.generation) in seen:
                return
            seen.add((obj.idnum, obj.generation))
            obj = obj.get_object()
        if isinstance(obj, DictionaryObject):
            if obj.get("/Subtype") == "/Type3":
                boxes = []
                for proc in obj["/CharProcs"].get_object().values():
                    m = D1.search(proc.get_object().get_data()[:200])
                    if m is None:  # a d0 (coloured) glyph has no box: then claim nothing (all zeros)
                        boxes = None
                        break
                    llx, lly, urx, ury = (float(v) for v in m.groups()[2:])
                    boxes.append((min(llx, urx), min(lly, ury), max(llx, urx), max(lly, ury)))
                box = [0, 0, 0, 0] if not boxes else [min(b[0] for b in boxes), min(b[1] for b in boxes),
                                                       max(b[2] for b in boxes), max(b[3] for b in boxes)]
                obj[NameObject("/FontBBox")] = ArrayObject(FloatObject(v) for v in box)
                fixed += 1
            for key, value in obj.items():
                if key != "/Parent":
                    visit(value)
        elif isinstance(obj, ArrayObject):
            for value in obj:
                visit(value)

    for page in writer.pages:
        visit(page.indirect_reference)
    return fixed


def to_cmyk(gs, src, dst):
    """Ghostscript's pdfwrite converts every colour to CMYK; then the Type 3 font boxes are repaired."""
    with tempfile.TemporaryDirectory() as tmp:
        gs_out = os.path.join(tmp, "cmyk.pdf")
        subprocess.run([gs, "-dSAFER", "-dBATCH", "-dNOPAUSE", "-dQUIET", "-sDEVICE=pdfwrite",
                        "-dCompatibilityLevel=1.4",  # 1.4 or later keeps transparency live instead of rasterising it
                        "-sColorConversionStrategy=CMYK", "-sProcessColorModel=DeviceCMYK", "-dAutoRotatePages=/None",
                        "-dDownsampleColorImages=false", "-dDownsampleGrayImages=false", "-dDownsampleMonoImages=false",
                        "-dAutoFilterColorImages=false", "-dColorImageFilter=/FlateEncode",
                        "-dAutoFilterGrayImages=false", "-dGrayImageFilter=/FlateEncode",
                        f"-sOutputFile={gs_out}", src], check=True)
        with open(gs_out, "rb") as f:
            data = f.read()
    writer = PdfWriter(clone_from=io.BytesIO(data))
    fixed = fix_type3_font_boxes(writer)
    with open(dst, "wb") as f:
        writer.write(f)
    return fixed


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--margin-mm", type=float, default=15.0, help="white margin at the sides (default 15)")
    args = ap.parse_args()
    scale, top_mm = add_margin(SRC, OUT_RGB, args.margin_mm)
    print(f"wrote {os.path.relpath(OUT_RGB, ROOT)}: scale {scale:.4f}, margins {args.margin_mm:.1f} mm at the sides "
          f"and {top_mm:.1f} mm at the top and bottom")
    gs = find_ghostscript()
    if gs is None:
        print("Ghostscript not found: no CMYK copy written")
        return
    fixed = to_cmyk(gs, OUT_RGB, OUT_CMYK)
    print(f"wrote {os.path.relpath(OUT_CMYK, ROOT)} (CMYK, {os.path.basename(gs)}; {fixed} Type 3 font boxes set)")


if __name__ == "__main__":
    main()
