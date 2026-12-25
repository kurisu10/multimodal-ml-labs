"""Generate clean terminal screenshots and Experiment2_Demo_Report.pdf for submission."""

from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table as RLTable,
    TableStyle,
)

EXP2_DIR = Path(__file__).resolve().parent
ASSETS_DIR = EXP2_DIR / "assets"
WS_DIR = EXP2_DIR / "data" / "papers_workspace"
LOG_PATH = ASSETS_DIR / "demo_terminal_outputs.txt"


def _load_mono_font(size: int = 15) -> ImageFont.FreeTypeFont:
    # NSimSun (subfont index 1 in simsun.ttc) is a true CJK+ASCII 2:1 monospace font on Windows
    simsun = Path("C:/Windows/Fonts/simsun.ttc")
    if simsun.exists():
        try:
            return ImageFont.truetype(str(simsun), size=size, index=1)
        except Exception:
            pass
    for path in (
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/msyh.ttc",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_terminal_card(
    title: str, lines: List[str], out_path: Path, font_size: int = 15
) -> None:
    """Render terminal command output onto a crisp dark-themed macOS-style terminal PNG."""
    font = _load_mono_font(font_size)
    title_font = _load_mono_font(font_size + 1)

    # Replace rare PDF glyphs (e.g., asterisk operator ∗ or fi ligature) for crisp rendering
    cleaned = [
        ln.rstrip().replace("∗", "*").replace("\ufb01", "fi").replace("\ufb02", "fl")
        for ln in lines
    ]
    max_cols = max(
        (sum(2 if ord(ch) > 127 else 1 for ch in ln) for ln in cleaned), default=80
    )
    width = max(1080, min(1720, int(max_cols * font_size * 0.54) + 72))
    line_h = int(font_size * 1.42)
    header_h = 44
    pad_x, pad_y = 26, 20
    height = header_h + pad_y * 2 + line_h * max(1, len(cleaned))

    img = Image.new("RGB", (width, height), (24, 27, 34))
    draw = ImageDraw.Draw(img)

    # Header bar
    draw.rectangle([(0, 0), (width, header_h)], fill=(36, 41, 51))
    for i, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        cx = 22 + i * 22
        cy = header_h // 2
        draw.ellipse([(cx - 6, cy - 6), (cx + 6, cy + 6)], fill=c)
    draw.text((96, 12), title, fill=(210, 218, 230), font=title_font)

    y = header_h + pad_y
    for ln in cleaned:
        if ln.startswith("$ "):
            color = (126, 231, 135)
        elif ln.startswith(("┌", "├", "└", "─", "│")):
            color = (180, 204, 235)
        elif "Topic Distribution" in ln or "Indexed " in ln or "Saved " in ln:
            color = (121, 192, 255)
        else:
            color = (230, 237, 243)
        draw.text((pad_x, y), ln, fill=color, font=font)
        y += line_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def build_folder_tree_lines(root: Path) -> List[str]:
    """Generate a clean folder tree of organized paper directories."""
    lines = [
        "$ tree /F Experiment2/data/papers_workspace",
        f"{root.name}/",
    ]
    dirs = sorted(d for d in root.iterdir() if d.is_dir())
    for d_idx, d in enumerate(dirs):
        pdfs = sorted(d.glob("*.pdf"))
        branch = "└── " if d_idx == len(dirs) - 1 else "├── "
        lines.append(f"{branch}{d.name}/  ({len(pdfs)} papers)")
        prefix = "    " if d_idx == len(dirs) - 1 else "│   "
        show_pdfs = pdfs[:5]
        for p_idx, p in enumerate(show_pdfs):
            is_last_item = (p_idx == len(show_pdfs) - 1) and (len(pdfs) <= 5)
            sub_b = "└── " if is_last_item else "├── "
            lines.append(f"{prefix}{sub_b}{p.name}")
        if len(pdfs) > 5:
            lines.append(f"{prefix}└── ... ({len(pdfs) - 5} more PDFs)")
    return lines


def parse_sections(log_text: str) -> List[Tuple[str, List[str]]]:
    sections: List[Tuple[str, List[str]]] = []
    cur_cmd = None
    cur_lines: List[str] = []
    skip_err = False
    for raw_ln in log_text.splitlines():
        ln = raw_ln.rstrip("\r")
        if ln.startswith("$ python main.py "):
            if cur_cmd is not None:
                sections.append((cur_cmd, cur_lines))
            cur_cmd = ln
            cur_lines = [ln]
            skip_err = False
            continue
        if cur_cmd is None:
            continue
        # Strip PowerShell stderr wrapper noise emitted by tqdm
        if ln.startswith("python.exe :") or ln.startswith("At line:") or ln.startswith("+     $out"):
            skip_err = True
            continue
        if skip_err and (
            ln.startswith("    + CategoryInfo")
            or ln.startswith("    + FullyQualifiedErrorId")
            or ln.startswith("+            ~")
            or ln.strip() == ""
        ):
            if ln.strip() == "":
                skip_err = False
            continue
        skip_err = False
        cur_lines.append(ln)
    if cur_cmd is not None:
        sections.append((cur_cmd, cur_lines))
    return sections


def generate_screenshots() -> dict:
    text = LOG_PATH.read_text(encoding="utf-8")
    sections = parse_sections(text)

    def _find(keyword: str) -> List[str]:
        for cmd, lns in sections:
            if keyword in cmd:
                return lns
        return []

    out_paths = {}

    # 1. Organize papers (show top 20 rows + summary) & folder tree
    org_lines = _find("organize_papers")
    compact_org = []
    table_rows = 0
    for ln in org_lines:
        if ln.startswith("│ ") and not ln.startswith("│  #"):
            table_rows += 1
            if table_rows <= 16 or table_rows >= 34:
                compact_org.append(ln)
            elif table_rows == 17:
                compact_org.append("│ .. │ ... (middle 17 papers archived similarly) ...  │ ...            │  ...   │ ...                                      │")
        else:
            compact_org.append(ln)

    add_lines = _find("add_paper")
    p1 = ASSETS_DIR / "cli_organize_and_add.png"
    render_terminal_card(
        "Batch Organization (37 PDFs) & Single Paper Classification (add_paper)",
        compact_org + [""] + add_lines,
        p1,
        font_size=14,
    )
    out_paths["organize"] = p1

    # 2. Organized folder tree + DB stats
    tree_lines = build_folder_tree_lines(WS_DIR)
    stats_lines = _find("stats")
    p2 = ASSETS_DIR / "cli_folder_tree_and_stats.png"
    render_terminal_card(
        "Classified Folder Structure & ChromaDB Knowledge Base Stats",
        tree_lines + [""] + stats_lines,
        p2,
        font_size=14,
    )
    out_paths["tree_stats"] = p2

    # 3. Paper semantic search (ZH + EN + files-only)
    zh_lines = _find("Transformer")
    en_lines = _find("contrastive learning")
    fo_lines = _find("--files-only")
    p3 = ASSETS_DIR / "cli_search_paper_zh.png"
    render_terminal_card(
        "Cross-Lingual Semantic Paper Search (Chinese Query -> English Papers + Page & Snippet)",
        zh_lines,
        p3,
        font_size=14,
    )
    out_paths["search_zh"] = p3

    p4 = ASSETS_DIR / "cli_search_paper_en_and_files.png"
    render_terminal_card(
        "Semantic Paper Search (English Query) & File-Index Mode (--files-only)",
        en_lines[:28] + ["..."] + en_lines[-3:] + [""] + fo_lines,
        p4,
        font_size=14,
    )
    out_paths["search_en"] = p4

    return out_paths


def _fit_image(img_path: Path, max_w: float, max_h: float) -> RLImage:
    with Image.open(img_path) as im:
        w, h = im.size
    scale = min(max_w / w, max_h / h)
    return RLImage(str(img_path), width=w * scale, height=h * scale)


def build_pdf_report(screenshots: dict) -> Path:
    pdf_path = EXP2_DIR / "Experiment2_Demo_Report.pdf"

    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    if font_path.exists():
        pdfmetrics.registerFont(TTFont("MSYH", str(font_path), subfontIndex=0))
        base_font = "MSYH"
    else:
        base_font = "Helvetica"

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CNTitle",
        parent=styles["Title"],
        fontName=base_font,
        fontSize=20,
        leading=26,
        spaceAfter=10,
        textColor=colors.HexColor("#1a2b49"),
    )
    h1_style = ParagraphStyle(
        "CNH1",
        parent=styles["Heading1"],
        fontName=base_font,
        fontSize=13.5,
        leading=19,
        spaceBefore=12,
        spaceAfter=6,
        textColor=colors.HexColor("#1d4ed8"),
    )
    body_style = ParagraphStyle(
        "CNBody",
        parent=styles["BodyText"],
        fontName=base_font,
        fontSize=9.8,
        leading=15,
        spaceAfter=6,
        textColor=colors.HexColor("#222222"),
    )
    caption_style = ParagraphStyle(
        "CNCaption",
        parent=styles["BodyText"],
        fontName=base_font,
        fontSize=8.8,
        leading=12,
        alignment=1,
        textColor=colors.HexColor("#555555"),
        spaceAfter=8,
    )

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
    )
    max_w = A4[0] - 3.2 * cm

    story = []
    story.append(Paragraph("实验二演示报告：本地 AI 智能文献与图像管理助手", title_style))
    story.append(
        Paragraph(
            "Local Multimodal AI Agent — 基于 SentenceTransformers + CLIP + ChromaDB 的本地多模态知识库管理与语义检索系统",
            body_style,
        )
    )
    story.append(Spacer(1, 0.2 * cm))

    # Section 1: Overview & Tech Stack
    story.append(Paragraph("1. 系统架构与技术选型", h1_style))
    story.append(
        Paragraph(
            "本项目构建了一个完全本地化运行的 Python 多模态 AI 助手，通过仓库根目录统一命令行入口 main.py 实现对本地学术论文 PDF 与图像素材的语义索引、跨语言检索、自动主题分类归档以及以文搜图。",
            body_style,
        )
    )

    tech_data = [
        ["模块", "技术选型 / 模型", "核心作用"],
        ["文本语义编码", "paraphrase-multilingual-MiniLM-L12-v2", "支持中英文跨语言论文检索与零样本主题分类"],
        ["多模态图文编码", "openai/clip-vit-large-patch14 (CUDA)", "提取图像与文本统一语义向量，支持以文搜图"],
        ["向量数据库", "ChromaDB (PersistentClient, Cosine)", "本地持久化存储论文分块与图像向量，毫秒级检索"],
        ["PDF 解析分块", "pypdf (按页解析 + 重叠滑动窗口)", "保留精确页码、自动提取标题与摘要片段"],
        ["命令行交互", "argparse + rich + matplotlib", "统一 CLI 入口、结构化表格输出与检索拼图导出"],
    ]
    tbl = RLTable(tech_data, colWidths=[3.3 * cm, 6.8 * cm, 7.6 * cm])
    tbl.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), base_font),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6fc")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 0.3 * cm))

    # Section 2: Auto-classification & Folder Structure
    story.append(Paragraph("2. 智能文献自动分类、单文件入库与目录整理", h1_style))
    story.append(
        Paragraph(
            "使用附录下载的 38 篇真实 arXiv 论文进行端到端测试：先通过 organize_papers 一键整理 37 篇未归类论文至 CV、NLP、Multimodal、Generative、RL、Embodied 六大主题子目录，再通过 add_paper 演示单篇新论文（Attention Is All You Need）自动解析归档并实时写入 ChromaDB 索引。",
            body_style,
        )
    )
    story.append(_fit_image(screenshots["organize"], max_w, 12.2 * cm))
    story.append(Paragraph("图 1：批量自动整理（organize_papers）与单篇论文添加归档（add_paper）运行截图", caption_style))

    story.append(PageBreak())
    story.append(Paragraph("2.2 分类整理后的文件夹结构与知识库统计", h1_style))
    story.append(
        Paragraph(
            "整理完成后，所有 38 篇 PDF 均自动移动至对应主题子目录，未归类文件剩余 0 篇；ChromaDB 内同步持久化了全部 38 篇论文的 4,000+ 文本分块与 128 张 COCO128 图像向量。",
            body_style,
        )
    )
    story.append(_fit_image(screenshots["tree_stats"], max_w, 15.5 * cm))
    story.append(Paragraph("图 2：自动归档后的文件夹目录结构与 ChromaDB 知识库统计（stats）", caption_style))

    # Section 3: Semantic Paper Search (clean new page with both Figure 3 & Figure 4)
    story.append(PageBreak())
    story.append(Paragraph("3. 论文自然语言语义搜索（跨语言问答 + 片段页码 + 文件索引）", h1_style))
    story.append(
        Paragraph(
            "系统支持中文与英文自然语言提问，直接定位最相关的英文论文文件、精确页码以及匹配正文片段；同时提供 --files-only 模式用于快速输出相关文件路径列表。",
            body_style,
        )
    )
    story.append(_fit_image(screenshots["search_zh"], max_w, 10.6 * cm))
    story.append(Paragraph('图 3：中文自然语言提问 "Transformer 的核心架构是什么？" 跨语言命中 ViT / Attention Is All You Need / DETR（附页码与片段）', caption_style))
    story.append(_fit_image(screenshots["search_en"], max_w, 10.6 * cm))
    story.append(Paragraph("图 4：英文语义提问（CLIP / BLIP / SigLIP 2 对比学习）及 --files-only 文件索引模式运行截图", caption_style))

    # Section 4: Text-to-Image Search (clean new page with all 3 visual contact sheets)
    story.append(PageBreak())
    story.append(Paragraph("4. 本地图像管理与以文搜图（COCO128 数据集）", h1_style))
    story.append(
        Paragraph(
            "对 COCO128 数据集全部 128 张真实场景图片执行 index_images 编码入库后，使用 CLIP ViT-L/14 进行英文及中文自然语言以文搜图，并自动导出 Top-5 视觉检索结果拼图。",
            body_style,
        )
    )

    for fname, cap in [
        ("search_image_giraffe.png", '图 5：以文搜图查询 "a giraffe eating leaves"（Top-1~4 均精准命中长颈鹿场景）'),
        ("search_image_tennis.png", '图 6：以文搜图查询 "a person playing tennis on a court"（Top-1~4 均精准命中网球比赛场景）'),
        ("search_image_bus_zh.png", '图 7：中文以文搜图查询 "城市街道上的公交车"（精准召回多张城市公交车与校车场景）'),
    ]:
        img_p = ASSETS_DIR / fname
        if img_p.exists():
            story.append(_fit_image(img_p, max_w, 6.2 * cm))
            story.append(Paragraph(cap, caption_style))

    doc.build(story)
    return pdf_path


def main() -> None:
    shots = generate_screenshots()
    pdf_path = build_pdf_report(shots)
    print("Generated screenshots:", list(shots.keys()))
    print("Generated PDF report:", pdf_path)


if __name__ == "__main__":
    main()
