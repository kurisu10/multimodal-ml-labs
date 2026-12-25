"""
Unified CLI Entry Point for Experiment 2: Local Multimodal AI Agent.

Supported commands:
  python main.py index_papers <dir_path>
  python main.py index_images <dir_path>
  python main.py add_paper <pdf_path> --topics "CV,NLP,RL,Multimodal,Generative,Embodied"
  python main.py organize_papers <dir_path> --topics "CV,NLP,RL,Multimodal,Generative,Embodied"
  python main.py search_paper "<query>" [--top-k 5] [--files-only]
  python main.py search_image "<query>" [--top-k 5] [--save-grid out.png]
  python main.py stats
  python main.py download_data [--max-papers 50]
"""

import argparse
import sys
from pathlib import Path
from typing import List

from rich.console import Console
from rich.table import Table

# Ensure repository root is importable regardless of working directory
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Experiment2.src.config import (
    DEFAULT_CLIP_MODEL,
    DEFAULT_DATA_DIR,
    DEFAULT_DB_DIR,
    DEFAULT_TEXT_MODEL,
)
from Experiment2.src.download_data import download_coco128, download_papers
from Experiment2.src.embedders import ClipEmbedder, TextEmbedder
from Experiment2.src.image_manager import ImageManager
from Experiment2.src.paper_manager import PaperManager
from Experiment2.src.vector_store import MultimodalVectorStore

console = Console()


def _parse_topics(topics_str: str) -> List[str]:
    return [t.strip() for t in topics_str.split(",") if t.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Local Multimodal AI Agent for Intelligent Paper & Image Management",
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=DEFAULT_DB_DIR,
        help="Path to persistent ChromaDB directory",
    )
    parser.add_argument(
        "--text-model",
        type=str,
        default=DEFAULT_TEXT_MODEL,
        help="SentenceTransformers model ID or local path",
    )
    parser.add_argument(
        "--clip-model",
        type=str,
        default=DEFAULT_CLIP_MODEL,
        help="CLIP model ID or local path",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. index_papers
    p_idx_papers = subparsers.add_parser(
        "index_papers", help="Import and index all PDF papers in a directory"
    )
    p_idx_papers.add_argument("dir_path", type=Path, help="Directory containing PDFs")
    p_idx_papers.add_argument(
        "--no-recursive", action="store_true", help="Only scan top-level directory"
    )

    # 2. index_images
    p_idx_imgs = subparsers.add_parser(
        "index_images", help="Import and index all images in a directory"
    )
    p_idx_imgs.add_argument("dir_path", type=Path, help="Directory containing images")
    p_idx_imgs.add_argument(
        "--no-recursive", action="store_true", help="Only scan top-level directory"
    )
    p_idx_imgs.add_argument("--batch-size", type=int, default=32)

    # 3. add_paper
    p_add = subparsers.add_parser(
        "add_paper",
        help="Analyze a single PDF, classify into topics, move to topic folder, and index",
    )
    p_add.add_argument("path", type=Path, help="Path to the PDF file")
    p_add.add_argument(
        "--topics",
        type=str,
        required=True,
        help='Comma-separated topic list, e.g. "CV,NLP,RL,Multimodal,Generative,Embodied"',
    )
    p_add.add_argument(
        "--target-dir",
        type=Path,
        default=None,
        help="Destination root directory for topic subfolders (defaults to PDF parent dir)",
    )
    p_add.add_argument(
        "--copy",
        action="store_true",
        help="Copy file into topic subfolder instead of moving",
    )

    # 4. organize_papers
    p_org = subparsers.add_parser(
        "organize_papers",
        help="Batch scan a directory of PDFs, classify by topic, archive into subfolders, and index",
    )
    p_org.add_argument("dir_path", type=Path, help="Directory containing unorganized PDFs")
    p_org.add_argument(
        "--topics",
        type=str,
        required=True,
        help='Comma-separated topic list, e.g. "CV,NLP,RL,Multimodal,Generative,Embodied"',
    )
    p_org.add_argument(
        "--target-dir",
        type=Path,
        default=None,
        help="Destination root directory (defaults to dir_path)",
    )
    p_org.add_argument(
        "--copy",
        action="store_true",
        help="Copy PDFs into topic subfolders instead of moving",
    )

    # 5. search_paper
    p_sp = subparsers.add_parser(
        "search_paper", help="Semantic natural-language search over indexed PDF papers"
    )
    p_sp.add_argument("query", type=str, help="Natural language question or keywords")
    p_sp.add_argument("--top-k", type=int, default=5, help="Number of results to return")
    p_sp.add_argument(
        "--topic", type=str, default=None, help="Optional topic filter"
    )
    p_sp.add_argument(
        "--files-only",
        action="store_true",
        help="Return only matching file paths for quick file location",
    )

    # 6. search_image
    p_si = subparsers.add_parser(
        "search_image", help="Text-to-image semantic search over indexed local images"
    )
    p_si.add_argument("query", type=str, help="Natural language visual description")
    p_si.add_argument("--top-k", type=int, default=5, help="Number of images to return")
    p_si.add_argument(
        "--save-grid",
        type=Path,
        default=None,
        help="Optional output PNG path to save a visual contact sheet of top matches",
    )

    # 7. stats
    subparsers.add_parser("stats", help="Show vector database index statistics")

    # 8. download_data
    p_dl = subparsers.add_parser(
        "download_data", help="Download reference COCO128 images and arXiv papers"
    )
    p_dl.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_dl.add_argument("--max-papers", type=int, default=50)
    p_dl.add_argument("--skip-papers", action="store_true")
    p_dl.add_argument("--skip-coco", action="store_true")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "download_data":
        if not args.skip_coco:
            download_coco128(args.data_dir)
        if not args.skip_papers:
            download_papers(args.data_dir, max_papers=args.max_papers)
        return

    store = MultimodalVectorStore(db_dir=args.db_dir)

    if args.command == "stats":
        info = store.stats()
        table = Table(title="Local Multimodal AI Agent - Knowledge Base Stats")
        table.add_column("Metric", style="bold cyan")
        table.add_column("Value")
        table.add_row("Vector DB Path", info["db_dir"])
        table.add_row("Indexed Papers", str(info["paper_count"]))
        table.add_row("Indexed Paper Chunks", str(info["paper_chunk_count"]))
        table.add_row("Indexed Images", str(info["image_count"]))
        if info["paper_topics"]:
            topic_str = ", ".join(
                f"{k}: {v}" for k, v in sorted(info["paper_topics"].items())
            )
            table.add_row("Papers by Topic", topic_str)
        console.print(table)
        return

    if args.command in ("index_papers", "add_paper", "organize_papers", "search_paper"):
        text_embedder = TextEmbedder(model_name=args.text_model)
        paper_mgr = PaperManager(store=store, embedder=text_embedder)

        if args.command == "index_papers":
            res = paper_mgr.index_papers(
                args.dir_path, recursive=not args.no_recursive
            )
            console.print(
                f"[bold green]Indexed {res['indexed']}/{res['found']} papers "
                f"({res['chunks']} chunks, {res['failed']} failed).[/bold green]"
            )

        elif args.command == "add_paper":
            topics = _parse_topics(args.topics)
            res = paper_mgr.add_paper(
                pdf_path=args.path,
                topics=topics,
                target_root=args.target_dir,
                copy_only=args.copy,
            )
            table = Table(title="Single Paper Classification & Archiving Result")
            table.add_column("Field", style="bold cyan")
            table.add_column("Value")
            table.add_row("Filename", res.filename)
            table.add_row("Detected Title", res.title)
            table.add_row("Assigned Topic", f"[bold green]{res.assigned_topic}[/bold green]")
            table.add_row("Confidence", f"{res.confidence:.4f}")
            table.add_row("Archived Path", str(res.dst_path))
            score_summary = ", ".join(
                f"{k}={v:.3f}"
                for k, v in sorted(res.topic_scores.items(), key=lambda x: -x[1])
            )
            table.add_row("All Topic Scores", score_summary)
            console.print(table)

        elif args.command == "organize_papers":
            topics = _parse_topics(args.topics)
            results = paper_mgr.organize_papers(
                dir_path=args.dir_path,
                topics=topics,
                target_root=args.target_dir,
                copy_only=args.copy,
            )
            table = Table(title=f"Batch Paper Organization Summary ({len(results)} PDFs)")
            table.add_column("#", justify="right")
            table.add_column("Filename", style="cyan")
            table.add_column("Assigned Topic", style="bold green")
            table.add_column("Score", justify="right")
            table.add_column("Destination")
            topic_counter = {}
            for idx, r in enumerate(results, start=1):
                topic_counter[r.assigned_topic] = topic_counter.get(r.assigned_topic, 0) + 1
                table.add_row(
                    str(idx),
                    r.filename,
                    r.assigned_topic,
                    f"{r.confidence:.4f}",
                    str(r.dst_path.parent.name + "/" + r.filename),
                )
            console.print(table)
            summary_str = " | ".join(
                f"{k}: {v}" for k, v in sorted(topic_counter.items())
            )
            console.print(f"[bold]Topic Distribution:[/bold] {summary_str}")

        elif args.command == "search_paper":
            hits = paper_mgr.search_paper(
                query=args.query,
                top_k=args.top_k,
                topic_filter=args.topic,
            )
            if not hits:
                console.print("[yellow]No matching papers found. Have you run index_papers?[/yellow]")
                return

            if args.files_only:
                for idx, h in enumerate(hits, start=1):
                    print(f"{idx}. [{h.score:.4f}] {h.file_path}")
                return

            table = Table(
                title=f'Semantic Paper Search Results for: "{args.query}"',
                show_lines=True,
            )
            table.add_column("Rank", justify="right", width=4)
            table.add_column("Score", justify="right", width=7)
            table.add_column("Topic", style="green", width=11)
            table.add_column("Paper & Page", style="cyan", width=32)
            table.add_column("Matched Snippet")
            for idx, h in enumerate(hits, start=1):
                table.add_row(
                    str(idx),
                    f"{h.score:.4f}",
                    h.topic,
                    f"{h.filename}\n(Page {h.page_num})\n{h.title[:65]}",
                    h.snippet,
                )
            console.print(table)
        return

    if args.command in ("index_images", "search_image"):
        clip_embedder = ClipEmbedder(model_name=args.clip_model)
        img_mgr = ImageManager(store=store, clip_embedder=clip_embedder)

        if args.command == "index_images":
            res = img_mgr.index_images(
                args.dir_path,
                recursive=not args.no_recursive,
                batch_size=args.batch_size,
            )
            console.print(
                f"[bold green]Indexed {res['indexed']}/{res['found']} images into ChromaDB.[/bold green]"
            )

        elif args.command == "search_image":
            hits = img_mgr.search_image(
                query=args.query,
                top_k=args.top_k,
                save_grid=args.save_grid,
            )
            if not hits:
                console.print("[yellow]No matching images found. Have you run index_images?[/yellow]")
                return

            table = Table(title=f'Text-to-Image Search Results for: "{args.query}"')
            table.add_column("Rank", justify="right")
            table.add_column("Score", justify="right")
            table.add_column("Filename", style="cyan")
            table.add_column("Resolution", justify="center")
            table.add_column("File Path")
            for idx, h in enumerate(hits, start=1):
                table.add_row(
                    str(idx),
                    f"{h.score:.4f}",
                    h.filename,
                    f"{h.width}x{h.height}",
                    h.file_path,
                )
            console.print(table)
            if args.save_grid:
                console.print(f"[green]Saved visual contact sheet to: {args.save_grid}[/green]")


if __name__ == "__main__":
    main()
