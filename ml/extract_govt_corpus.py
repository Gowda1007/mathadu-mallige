"""Extract clean Kannada Unicode text from Karnataka Government PDFs (e-Rajyapatra, Acts, Circulars).

Usage:
1. Drop official PDFs into `ml/data/govt_pdfs/`
2. Run: `python ml/extract_govt_corpus.py`
3. Clean `.txt` files are written to `ml/data/govt_kannada/`, ready for
   `extract_govt_corpus_pairs()` or KenLM / vocabulary building.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

KANNADA_CHAR_RE = re.compile(r"[\u0C80-\u0CFF]")


def is_kannada_line(line: str, min_chars: int = 12, min_kn_ratio: float = 0.35) -> bool:
    clean = " ".join(line.split()).strip()
    if len(clean) < min_chars:
        return False
    kn_count = len(KANNADA_CHAR_RE.findall(clean))
    return (kn_count / max(1, len(clean))) >= min_kn_ratio


def extract_pdf_text(pdf_path: Path) -> list[str]:
    import fitz  # PyMuPDF

    lines: list[str] = []
    with fitz.open(pdf_path) as doc:
        for page in doc:
            text = page.get_text("text")
            for raw_line in text.splitlines():
                clean = " ".join(raw_line.split()).strip()
                if is_kannada_line(clean):
                    lines.append(clean)
    return lines


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract Kannada Unicode corpus from govt PDFs")
    p.add_argument("--pdf-dir", default="ml/data/govt_pdfs")
    p.add_argument("--out-dir", default="ml/data/govt_kannada")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    pdf_dir = Path(args.pdf_dir)
    out_dir = Path(args.out_dir)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {pdf_dir}. Drop e-Rajyapatra / Legislature PDFs there and re-run.")
        return

    total_lines = 0
    scanned_pdfs = []
    for pdf in pdfs:
        lines = extract_pdf_text(pdf)
        if not lines:
            scanned_pdfs.append(pdf.name)
            continue
        out_txt = out_dir / f"{pdf.stem}.txt"
        out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
        total_lines += len(lines)
        print(f"[OK] {pdf.name} -> {out_txt.name} ({len(lines)} Kannada lines)")

    print(f"Done. Extracted {total_lines} total Kannada lines into {out_dir}.")
    if scanned_pdfs:
        print(
            "Scanned/non-Unicode PDFs (need OCR via kannada-ocr env):",
            ", ".join(scanned_pdfs),
        )


if __name__ == "__main__":
    main()
