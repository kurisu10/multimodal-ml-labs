
## Lab Experiment 1: Noisy Label Detection with Multimodal Models

### 📖 Overview

This experiment focuses on data quality and the application of multimodal representation learning. You are provided with a dataset of images where a subset of the labels contains errors (noise). Your objective is to utilize a pre-trained multimodal model (such as CLIP) to identify and filter out these mislabeled images.

### 📂 Data Description

The dataset is organized as follows:

- Image Directory: `Experiment1_Image/`
  - Contains 441 images in total.
  - Each image depicts a single object category.
  - The dataset spans 97 distinct object categories.
- Metadata File: `experiment_1_infos.json`
  - A JSON file containing the annotation information for each image.
  - Structure:

```json
[
  {
    "image_name": "001.jpg",
    "label": "goldfish"
  },
  ...
]
```

### 🎯 Task Requirements

The dataset contains 50 images with incorrect label annotations (noisy labels). Your goal is to identify these 50 specific images using a multimodal approach.

#### Output:

1. Output: Generate a list or a file containing the filenames of the identified noisy images and their true label.

### 🛠️ Getting Started

#### Prerequisites

Ensure you have Python installed along with the necessary libraries. We recommend using `PyTorch` and `clip`.

```bash
pip install torch torchvision
pip install git+https://github.com/openai/CLIP.git
# Or use transformers library
pip install transformers pillow
```

---

## 实验一：基于多模态模型的噪声标签检测

### 📖 实验概述

本实验主要关注数据质量与多模态表征学习的应用。实验提供了一个图像数据集，其中部分图像的标签存在错误（噪声）。你的目标是利用预训练的多模态模型（如 CLIP），识别并筛选出这些标签标注错误的图像。

### 📂 数据说明

数据集的组织结构如下：

- 图像目录：`Experiment1_Image/`
  - 共包含 441 张图像。
  - 每张图像展示单一类别的物体。
  - 数据集涵盖 97 个不同的物体类别。
- 标注文件：`experiment_1_infos.json`
  - 一个包含每张图像标注信息的 JSON 文件。
  - 文件结构：

```json
[
  {
    "image_name": "001.jpg",
    "label": "goldfish"
  },
  ...
]
```

### 🎯 实验要求

数据集中包含 50 张标签标注错误的图像（噪声标签）。你的目标是使用多模态方法识别出这 50 张图像。

#### 输出：

1. 输出：生成一个列表或文件，包含识别出的标签标注错误的图像文件名及其真实类别标签。

### 🛠️ 实验准备

#### 环境要求

请确保已安装 Python 及必要的依赖库。推荐使用 `PyTorch` 和 `clip`。

```bash
pip install torch torchvision
pip install git+https://github.com/openai/CLIP.git
# 或使用 transformers 库
pip install transformers pillow
```
