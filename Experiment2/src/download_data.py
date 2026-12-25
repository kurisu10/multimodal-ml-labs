"""Download reference test datasets (COCO128 images & Appendix arXiv papers)."""

import argparse
import concurrent.futures
import re
import ssl
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Tuple

from .config import DEFAULT_DATA_DIR, REPO_ROOT

COCO128_URL = (
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
)


def parse_paper_links_from_spec(spec_path: Path) -> List[Tuple[str, str]]:
    """Extract (title, pdf_url) pairs from Experiment2.md Appendix A."""
    text = spec_path.read_text(encoding="utf-8")
    pattern = re.compile(r"\|\s*([^|\n]+?)\s*\|\s*\[PDF\]\((https://arxiv\.org/pdf/[^)]+)\)\s*\|")
    return [(m.group(1).strip(), m.group(2).strip()) for m in pattern.finditer(text)]


def _safe_pdf_filename(title: str, url: str) -> str:
    arxiv_id = url.rstrip("/").split("/")[-1].replace(".pdf", "")
    slug = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")[:60]
    return f"{arxiv_id}_{slug}.pdf"


def _download_file(url: str, dst: Path, timeout: int = 35) -> Tuple[bool, str]:
    if dst.exists() and dst.stat().st_size > 10_000:
        return True, "cached"

    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (LocalMultimodalAgent/1.0)"},
    )
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            data = resp.read()
            if url.endswith(".zip") or data[:4] == b"%PDF":
                dst.write_bytes(data)
                return True, f"ok ({len(data) // 1024} KB)"
            return False, "invalid content (not PDF)"
    except Exception as exc:
        return False, str(exc)[:90]


def download_coco128(data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    """Download and extract COCO128 image dataset."""
    img_dir = data_dir / "coco128" / "images" / "train2017"
    if img_dir.exists() and len(list(img_dir.glob("*.jpg"))) >= 100:
        print(f"[COCO128] Already present: {img_dir}")
        return img_dir

    zip_path = data_dir / "coco128.zip"
    print(f"[COCO128] Downloading from {COCO128_URL} ...")
    ok, msg = _download_file(COCO128_URL, zip_path, timeout=90)
    if not ok:
        raise RuntimeError(f"Failed to download COCO128: {msg}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    count = len(list(img_dir.glob("*.jpg")))
    print(f"[COCO128] Extracted {count} images to {img_dir}")
    return img_dir


def download_papers(
    data_dir: Path = DEFAULT_DATA_DIR,
    spec_path: Path = REPO_ROOT / "Experiment2.md",
    max_papers: int = 50,
    workers: int = 6,
) -> Path:
    """Concurrently download reference arXiv papers listed in Experiment2.md."""
    papers_dir = data_dir / "papers_raw"
    papers_dir.mkdir(parents=True, exist_ok=True)
    items = parse_paper_links_from_spec(spec_path)[:max_papers]
    print(f"[Papers] Found {len(items)} paper links. Downloading to {papers_dir} ...")

    def _task(entry: Tuple[str, str]) -> Tuple[str, bool, str]:
        title, url = entry
        pdf_url = url if url.endswith(".pdf") else f"{url}.pdf"
        dst = papers_dir / _safe_pdf_filename(title, url)
        ok, msg = _download_file(pdf_url, dst)
        return dst.name, ok, msg

    succeeded = 0
    failed_items = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for fname, ok, msg in ex.map(_task, items):
            if ok:
                succeeded += 1
                print(f"  [OK] {fname} ({msg})")
            else:
                failed_items.append((fname, msg))
                print(f"  [SKIP] {fname} -> {msg}")

    print(
        f"[Papers] Done: {succeeded}/{len(items)} downloaded, {len(failed_items)} unavailable."
    )
    return papers_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Experiment 2 test datasets")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--max-papers", type=int, default=50)
    parser.add_argument("--skip-papers", action="store_true")
    parser.add_argument("--skip-coco", action="store_true")
    args = parser.parse_args()

    if not args.skip_coco:
        download_coco128(args.data_dir)
    if not args.skip_papers:
        download_papers(args.data_dir, max_papers=args.max_papers)


if __name__ == "__main__":
    main()
