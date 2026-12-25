"""Configuration defaults for the Local Multimodal AI Agent."""

import os
from pathlib import Path

EXP2_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = EXP2_DIR.parent
DEFAULT_DATA_DIR = EXP2_DIR / "data"


def resolve_default_db_dir() -> Path:
    """
    Resolve persistent ChromaDB storage path.
    ChromaDB's native HNSW C++ reader on Windows fails when loading persisted index
    files under non-ASCII paths (e.g., Chinese folder names). Automatically fall back
    to an ASCII path under the user's home directory when needed.
    """
    env_val = os.environ.get("AGENT_DB_DIR")
    if env_val:
        return Path(env_val)
    local_candidate = EXP2_DIR / "storage" / "chroma_db"
    if str(local_candidate).isascii():
        return local_candidate
    return Path.home() / ".local_multimodal_agent" / "chroma_db"


DEFAULT_DB_DIR = resolve_default_db_dir()

_LOCAL_TEXT_CANDIDATES = [
    Path.home() / ".cache" / "st_local" / "paraphrase-multilingual-MiniLM-L12-v2",
    Path.home() / ".cache" / "st_local" / "all-MiniLM-L6-v2",
]


def resolve_default_text_model() -> str:
    env_val = os.environ.get("AGENT_TEXT_MODEL")
    if env_val:
        return env_val
    for cand in _LOCAL_TEXT_CANDIDATES:
        if (cand / "config.json").exists() and (cand / "model.safetensors").exists():
            return str(cand)
    return "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


# Text embedding model: supports both Chinese and English semantic retrieval
DEFAULT_TEXT_MODEL = resolve_default_text_model()

# Prefer local cached CLIP ViT-L/14 if present, otherwise fallback to HF Hub ID
_LOCAL_CLIP_CANDIDATES = [
    Path.home() / ".cache" / "clip_local" / "clip-vit-large-patch14",
    Path.home() / ".cache" / "clip_local" / "clip-vit-base-patch32",
]


def resolve_default_clip_model() -> str:
    env_val = os.environ.get("AGENT_CLIP_MODEL")
    if env_val:
        return env_val
    for cand in _LOCAL_CLIP_CANDIDATES:
        if (cand / "config.json").exists() and (cand / "model.safetensors").exists():
            return str(cand)
    return "openai/clip-vit-large-patch14"


DEFAULT_CLIP_MODEL = resolve_default_clip_model()

# PDF chunking defaults
DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 180

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Domain enrichment hints for common ML/AI topic labels during zero-shot paper classification.
# Each topic maps to a list of clean prototype sentences (prompt ensembling).
# Any custom topic not in this table still works seamlessly using its raw name.
TOPIC_SYNONYM_HINTS = {
    "cv": [
        "Computer vision paper on image classification, object detection, and semantic or instance segmentation.",
        "Deep convolutional networks, residual learning, YOLO, Mask R-CNN, DETR, and visual backbone architectures.",
        "Self-supervised visual representation learning from images, masked autoencoders, DINO, and Segment Anything.",
    ],
    "computer vision": [
        "Computer vision paper on image classification, object detection, and semantic or instance segmentation.",
        "Visual representation learning, ResNet, YOLO, Mask R-CNN, DINO, and Segment Anything.",
    ],
    "nlp": [
        "Natural language processing, sequence transduction, machine translation, and attention-based Transformer architecture.",
        "Large language models, BERT, GPT, Llama, Qwen, DeepSeek, reasoning, and text understanding.",
        "Sentence embeddings, dense passage retrieval, open-domain question answering, and retrieval-augmented generation.",
    ],
    "natural language processing": [
        "Natural language processing, machine translation, language modeling, and Transformer text architectures.",
        "Large language models, BERT, GPT, dense passage retrieval, and retrieval-augmented generation.",
    ],
    "rl": [
        "Deep reinforcement learning, Markov decision processes, Q-learning, and playing Atari video games.",
        "Policy gradient methods, proximal policy optimization PPO, soft actor-critic, and maximum entropy control.",
        "Agent learning from environment rewards, value functions, and recurrent world models for control.",
    ],
    "reinforcement learning": [
        "Reinforcement learning, Q-learning, policy optimization, actor-critic algorithms, and reward maximization.",
        "Decision making agents playing Atari games and learning world models.",
    ],
    "multimodal": [
        "Multimodal vision-language pre-training aligning images and natural language text.",
        "CLIP, SigLIP, BLIP, BLIP-2, Flamingo, LLaVA, Florence-2, and Qwen-VL vision-language models.",
        "Visual instruction tuning, zero-shot image-text retrieval, image captioning, and visual question answering.",
    ],
    "vlm": [
        "Vision-language models, multimodal image-text pre-training, visual instruction tuning, and cross-modal alignment.",
    ],
    "generative": [
        "Deep generative modeling for image and video synthesis, probability density estimation, and latent variables.",
        "Variational autoencoders VAE, generative adversarial networks GAN, and likelihood-based generative models.",
        "Denoising diffusion probabilistic models DDPM, DDIM, latent diffusion, diffusion transformers, and flow matching.",
    ],
    "diffusion": [
        "Denoising diffusion models, score-based generative modeling, latent diffusion, and rectified flow image synthesis.",
    ],
    "embodied": [
        "Embodied artificial intelligence, robotic manipulation, and general-purpose robot control policies.",
        "Vision-language-action VLA models including RT-2, OpenVLA, pi-zero, and robotic action prediction.",
        "Physical world video prediction and planning for robotic agents interacting with environments.",
    ],
    "robotics": [
        "Robotics, embodied intelligence, vision-language-action models, and robotic manipulation control.",
    ],
}

# Lightweight Chinese-to-English visual phrase hints to boost CLIP retrieval on Chinese queries
ZH_VISUAL_HINTS = {
    "日落": "sunset",
    "夕阳": "sunset",
    "海边": "by the sea, beach, ocean",
    "大海": "ocean, sea",
    "海浪": "ocean wave",
    "冲浪": "surfing, surfer on a wave",
    "沙滩": "sandy beach",
    "猫": "cat",
    "狗": "dog",
    "小狗": "dog, puppy",
    "长颈鹿": "giraffe",
    "大象": "elephant",
    "斑马": "zebra",
    "熊": "bear",
    "鸟": "bird",
    "马": "horse",
    "牛": "cow",
    "羊": "sheep",
    "人": "person, people",
    "小孩": "child, kid",
    "男人": "man",
    "女人": "woman",
    "飞机": "airplane, aircraft",
    "火车": "train",
    "公交车": "bus",
    "巴士": "bus",
    "汽车": "car",
    "卡车": "truck",
    "自行车": "bicycle",
    "摩托车": "motorcycle",
    "船": "boat, ship",
    "网球": "tennis player playing tennis",
    "棒球": "baseball game, baseball player",
    "滑雪": "skiing, skier on snow",
    "滑板": "skateboard, skateboarding",
    "披萨": "pizza",
    "蛋糕": "cake",
    "热狗": "hot dog",
    "三明治": "sandwich",
    "香蕉": "banana",
    "苹果": "apple",
    "西兰花": "broccoli",
    "美食": "food, meal on a plate",
    "餐桌": "dining table with food",
    "厨房": "kitchen",
    "卧室": "bedroom with bed",
    "沙发": "couch, sofa",
    "电脑": "laptop computer",
    "笔记本": "laptop",
    "手机": "cell phone",
    "雨伞": "umbrella",
    "雨": "rainy street",
    "雪": "snow, winter",
    "街": "city street",
    "城市": "city street, urban",
    "建筑": "building",
    "红绿灯": "traffic light",
    "时钟": "clock tower, clock",
    "花瓶": "vase with flowers",
    "泰迪熊": "teddy bear",
    "风筝": "kite flying in the sky",
}
