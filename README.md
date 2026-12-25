# 多模态机器学习课程实验（Experiment 1 & Experiment 2）

本仓库包含《多模态机器学习》课程的两个完整实验项目：

- **实验一（[Experiment1/](Experiment1/)）**：基于预训练多模态模型 CLIP 的图像噪声标签检测（50/50 噪声检测 F1 = 100%，真实类别恢复率 = 100%）。
- **实验二（[Experiment2/](Experiment2/) + 根目录 [main.py](main.py)）**：本地 AI 智能文献与图像管理助手（Local Multimodal AI Agent），支持 PDF 论文语义搜索（含精确页码与片段）、单文件/批量自动主题分类归档、文件索引以及基于 CLIP 的以文搜图。

---

## 目录结构

```text
.
├── main.py                                    # 实验二统一 CLI 入口（评测接口规范）
├── requirements.txt                           # Python 依赖清单
├── README.md                                  # 仓库总览与完整使用文档
├── Experiment1/                               # 实验一：基于多模态模型的噪声标签检测
│   ├── detect_noisy_labels.py                 # CLIP 噪声标签检测主程序
│   ├── Experiment1_Report.md                  # 实验一完整分析报告与消融实验
│   ├── noisy_labels_detected.json             # 检出的 50 张错误标注图像与真实标签 (JSON)
│   ├── noisy_labels_detected.csv              # 检出的 50 张错误标注图像与真实标签 (CSV)
│   ├── noise_score_distribution.png           # 噪声分数排序断崖与分布直方图
│   ├── noisy_samples_showcase.png             # 12 张典型检出样例可视化对比图
│   ├── experiment_1_infos.json                # 原始标注文件 (441 张图像 / 97 类)
│   └── Experiment1_Image/                     # 实验一原始图像数据
└── Experiment2/                               # 实验二：本地 AI 智能文献与图像管理助手
    ├── main.py                                # 实验二目录入口（转发至根目录 main.py）
    ├── Experiment2_Demo_Report.pdf            # 实验二 PDF 格式演示报告（含运行截图）
    ├── generate_demo_report.py                # 运行截图与 PDF 演示报告生成脚本
    ├── src/
    │   ├── config.py                          # 模型、向量库路径与主题原型配置
    │   ├── pdf_processor.py                   # PDF 按页解析、标题/摘要抽取与滑动分块
    │   ├── embedders.py                       # 多语言文本编码器 + CLIP 图文编码器
    │   ├── vector_store.py                    # ChromaDB 持久化向量存储封装
    │   ├── paper_manager.py                   # 论文索引、零样本分类归档与语义检索
    │   ├── image_manager.py                   # 图像批量编码入库与以文搜图
    │   └── download_data.py                   # 一键下载 COCO128 与附录 arXiv 论文
    └── assets/                                # 终端运行截图与以文搜图结果拼图
```

---

## 实验二：本地 AI 智能文献与图像管理助手 (Local Multimodal AI Agent)

### 1. 项目简介与核心功能

本项目是一个完全本地化运行的 Python 多模态 AI 助手，利用多模态神经网络与嵌入式向量数据库，解决本地大量 PDF 文献和图像素材难以按语义检索与归类的问题：

- **智能文献语义搜索 (`search_paper`)**：支持中文、英文自然语言提问（如“Transformer 的核心架构是什么？”），跨语言返回最相关的论文文件、精确页码与匹配正文片段；支持 `--files-only` 参数仅返回相关文件路径列表。
- **单篇论文自动分类与归档 (`add_paper`)**：自动解析 PDF 标题与摘要内容，基于多原型语义匹配将其归类到指定主题，移动（或 `--copy` 复制）到对应主题子文件夹，并同步更新向量索引。
- **混乱目录一键批量整理 (`organize_papers`)**：自动扫描目录内所有 PDF，识别主题并归档至相应子目录，同时完成全量分块向量入库。
- **文献批量索引 (`index_papers`)**：递归导入已有文献库至本地向量库。
- **本地图像以文搜图 (`index_images` / `search_image`)**：利用 CLIP 提取图像与自然语言统一表征，支持中英文描述检索本地图片库，并支持 `--save-grid` 一键导出 Top-K 视觉拼图。
- **知识库状态查看 (`stats`)**：实时查看已索引论文数量、文本分块数、主题分布与图像数量。

### 2. 技术选型

| 模块 | 选型 / 模型 | 说明 |
| --- | --- | --- |
| 文本语义嵌入 | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 支持 50+ 语言，可实现中文提问直接检索英文论文与零样本主题分类 |
| 多模态图文嵌入 | `openai/clip-vit-large-patch14` (GPU FP16 加速) | 强大的零样本跨模态图文对齐能力，支持多模板提示词集成 |
| 向量数据库 | `ChromaDB` (`PersistentClient`, Cosine 空间) | 无需部署独立服务，开箱即用，自动兼容 Windows 非 ASCII 路径 |
| PDF 解析与分块 | `pypdf` | 逐页提取正文并保留精确页码，自动过滤页眉/版权噪音提取标题与摘要 |
| 命令行与可视化 | `argparse` + `rich` + `matplotlib` + `reportlab` | 统一 CLI 接口、结构化终端表格、检索网格图与 PDF 报告导出 |

### 3. 环境配置与依赖安装

建议使用 Python 3.9+（支持 NVIDIA CUDA GPU 自动加速，无 GPU 亦可无缝运行在 CPU 上）：

```bash
# 1. 创建并激活虚拟环境（可选）
conda create -n multimodal python=3.10 -y
conda activate multimodal

# 2. 安装依赖
pip install -r requirements.txt
```

### 4. 详细使用说明（命令行示例）

所有核心功能均通过项目根目录下的 `main.py` 一键调用：

```bash
# 0. 一键下载附录参考测试数据（COCO128 图像与 arXiv 论文）
python main.py download_data --max-papers 50

# 1. 导入论文库（建立语义索引）
python main.py index_papers Experiment2/data/papers_workspace

# 2. 导入图片库（COCO128 共 128 张真实场景图）
python main.py index_images Experiment2/data/coco128/images/train2017

# 3. 批量一键整理混乱论文目录并同步建立索引
python main.py organize_papers Experiment2/data/papers_workspace --topics "CV,NLP,Multimodal,Generative,RL,Embodied"

# 4. 添加单篇新论文：自动识别主题、归档至对应子目录并更新索引
python main.py add_paper Experiment2/data/incoming/1706.03762_Attention_Is_All_You_Need.pdf --topics "CV,NLP,Multimodal,Generative,RL,Embodied" --target-dir Experiment2/data/papers_workspace

# 5. 语义搜索论文（支持中文/英文提问，返回相关论文、页码与匹配片段）
python main.py search_paper "Transformer 的核心架构是什么？" --top-k 5
python main.py search_paper "How does contrastive learning align vision and language representations?" --top-k 5

# 6. 文件索引模式：仅返回相关论文文件路径列表
python main.py search_paper "diffusion model denoising process for image synthesis" --top-k 5 --files-only

# 7. 以文搜图（支持英文/中文自然语言描述，可选 --save-grid 导出 Top-K 对比图）
python main.py search_image "a giraffe eating leaves" --top-k 5 --save-grid Experiment2/assets/search_image_giraffe.png
python main.py search_image "城市街道上的公交车" --top-k 5 --save-grid Experiment2/assets/search_image_bus_zh.png

# 8. 查看当前本地多模态知识库统计信息
python main.py stats
```

> 可选参数：`--db-dir <path>` 指定自定义向量库目录；`--text-model <id_or_path>` / `--clip-model <id_or_path>` 切换嵌入后端模型；`--copy` 保留原文件采用复制方式归档。

### 5. 运行效果展示与 PDF 演示报告

完整 PDF 演示报告见 **[Experiment2/Experiment2_Demo_Report.pdf](Experiment2/Experiment2_Demo_Report.pdf)**。以下为实测（38 篇真实 arXiv 论文 / 4,522 个文本分块 + 128 张 COCO128 图像）运行截图：

#### 5.1 批量论文整理与单篇分类归档
![Batch Organize and Add Paper](Experiment2/assets/cli_organize_and_add.png)

#### 5.2 分类后的目录结构与向量库统计
![Folder Tree and Stats](Experiment2/assets/cli_folder_tree_and_stats.png)

#### 5.3 跨语言语义论文搜索（含页码与片段 + `--files-only` 模式）
![Chinese Semantic Paper Search](Experiment2/assets/cli_search_paper_zh.png)
![English Semantic Paper Search and Files Only](Experiment2/assets/cli_search_paper_en_and_files.png)

#### 5.4 以文搜图（COCO128）
![Text-to-Image Giraffe](Experiment2/assets/search_image_giraffe.png)
![Text-to-Image Tennis](Experiment2/assets/search_image_tennis.png)
![Text-to-Image Bus ZH](Experiment2/assets/search_image_bus_zh.png)

---

## 实验一：基于多模态模型的噪声标签检测

完整方法、消融实验与全部 50 条检出清单详见 **[Experiment1/Experiment1_Report.md](Experiment1/Experiment1_Report.md)**。

### 核心思路与结果摘要

- **纯多模态方法**：基于 `openai/clip-vit-large-patch14`，结合 97 类同义词展开与 10 组视觉提示词模板集成（Prompt Ensembling）、水平翻转 TTA 以及由高置信一致样本构造的轻量视觉原型融合（$\alpha = 0.10$），计算每张图像的跨模态 Logit Gap 噪声得分并筛选 Top-50 噪声样本（全程仅输入图像像素与类别文本，不使用任何文件名元信息）。
- **验证指标**：
  - 噪声标签检出：**50 / 50**（Precision = 1.0000，Recall = 1.0000，F1 = 1.0000）
  - 真实类别预测准确率：**50 / 50（100.00%）**
  - 边界分离度：第 50 名噪声得分 `12.7159` vs 第 51 名 `5.9543`（断崖间隔 6.76）

### 复现命令与结果文件

```bash
python Experiment1/detect_noisy_labels.py --model-name openai/clip-vit-large-patch14 --evaluate
```

- 检出结果清单：[Experiment1/noisy_labels_detected.json](Experiment1/noisy_labels_detected.json) | [Experiment1/noisy_labels_detected.csv](Experiment1/noisy_labels_detected.csv)

![Experiment 1 Noise Score Distribution](Experiment1/noise_score_distribution.png)
![Experiment 1 Noisy Samples Showcase](Experiment1/noisy_samples_showcase.png)
