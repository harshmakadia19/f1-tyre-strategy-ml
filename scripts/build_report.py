"""Render reports/final_report.md to reports/final_report.pdf.

Needs pandoc and Google Chrome / Chromium (headless). Math is rendered as
MathML, so no LaTeX installation is needed.

    python -m scripts.build_report
"""
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"


def main():
    md, html, pdf = REP / "final_report.md", REP / "final_report.html", REP / "final_report.pdf"
    subprocess.run(["pandoc", str(md), "-o", str(html), "--standalone", "--mathml", "--embed-resources",
                    "--css", str(REP / "report.css"), "--resource-path", str(REP),
                    "--metadata", "pagetitle=F1 Tyre Strategy ML Report"], check=True, cwd=REP)
    chrome = next((c for c in ["google-chrome", "chromium", "chromium-browser", "chrome"] if shutil.which(c)), None)
    if chrome is None:
        print(f"Chrome not found; open {html} in a browser and print to PDF.")
        return
    subprocess.run([chrome, "--headless", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True)
    print(f"wrote {pdf.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
