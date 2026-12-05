"""Render poster_html_v2/poster.html to poster_preview.pdf (A1) and poster_preview.png, and report any overflow.

  python -I poster_html_v2/render.py        # needs playwright (pip install playwright; playwright install chromium)
  python -I poster_html_v2/poster_print.py  # then the print files: poster_print.pdf and poster_print_cmyk.pdf
"""
import os
import sys

from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
url = "file://" + os.path.join(HERE, "poster.html")

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 2245, "height": 3179})  # 594 x 841 mm at 96 dpi
    pg.goto(url)
    pg.wait_for_load_state("networkidle")
    pg.evaluate("document.fonts.ready")
    # overflow check: each column's content must fit its box
    info = pg.evaluate("""() => {
      const out = [];
      document.querySelectorAll('.col').forEach((c, i) => {
        const last = c.lastElementChild.getBoundingClientRect().bottom;
        out.push({col: i, box_bottom_px: Math.round(c.getBoundingClientRect().bottom), content_bottom_px: Math.round(last)});
      });
      const f = document.querySelector('footer').getBoundingClientRect();
      out.push({footer_top_px: Math.round(f.top), footer_bottom_px: Math.round(f.bottom),
                poster_bottom_px: Math.round(document.querySelector('.poster').getBoundingClientRect().bottom)});
      return out;
    }""")
    for row in info:
        print(row)
    # exact A1 in points (1684.08 x 2383.92 pt), the same page size as the original poster files
    pg.pdf(path=os.path.join(HERE, "poster_preview.pdf"), width="594mm", height="33.11in", print_background=True,
           margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
    pg.screenshot(path=os.path.join(HERE, "poster_preview.png"), full_page=False,
                  clip={"x": 0, "y": 0, "width": 2245, "height": 3179})
    b.close()
print("wrote poster_preview.pdf and poster_preview.png")
