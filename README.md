# Flickr30k 图像描述生成

给定一张图片，生成一句英文描述。这个课设实现了数据加载、CNN–LSTM 基线、空间注意力、训练与断点续跑、Greedy / Beam Search、评价与注意力可视化。除了 BLEU 和 CIDEr，我们还抽查真实图片，判断描述有没有认错主要人物、动作或场景。

详细实验、结果与局限见 [实验总结](docs/EXPERIMENT_SUMMARY.md)。

## 当前进度

| 版本 | 状态 |
| --- | --- |
| `main` | ResNet50 + LSTM 基线、均匀空间上下文、加性注意力；已完成全量训练和验证 |
| `attention-gate` | 已完成 Gate 开关对照，以及两组 Beam 3 的完整测试集评估 |
| 本地 `clip-spatial-encoder` / `siglip-spatial-encoder` | CLIP RN50、SigLIP `7×7` 的 5,000 张图 × 5 轮对照已完成 |
| `siglip-native-grid`（本分支） | 包含 Gate、CLIP 和 SigLIP 实验代码；SigLIP 原生 `14×14` 第 18 轮早停，采用第 14 轮 checkpoint |

**全量验证结果**：与历史 ResNet50 Attention（Gate 关）相比，SigLIP `14×14` 的 Beam 3 BLEU-4 从 `0.2211` 到 `0.3257`，CIDEr 从 `0.4522` 到 `0.7178`。在随机抽取的 100 张验证图上，匿名 A/B 的 AI 单评审中，无明显大错从 `42/100` 增至 `68/100`。本轮未用测试集，也没有匹配的 `7×7` 全量结果，不能单独归因于网格变细。

**这里的 SigLIP 是公开预训练的视觉 Transformer，不是本项目从零实现或训练的。** 实验只接入冻结的视觉编码器，项目里的 Attention + LSTM 解码器负责生成句子。

## 环境与数据

在项目根目录执行。首次安装建议使用 Python 3.12；GPU 训练需要 CUDA 可用，请安装与本机驱动匹配的 PyTorch 和 torchvision。

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python -m pytest
```

按数据许可自行准备 Flickr30k 图片和带划分信息的 Karpathy 风格 JSON 标注。训练器从 JSON 的 `split` 字段读取划分。

```text
data/flickr30k/
├── dataset_flickr30k.json
└── flickr30k-images/
    └── *.jpg
```

使用 **29,000 张训练图、1,014 张验证图、1,000 张测试图**，三个划分的图片互不重叠。词表仅从训练集文本建立；验证集用于早停和选 checkpoint；测试集只在模型与解码设置锁定后单独评估。仓库不包含数据、权重或生成产物。

## 在 `main` 上运行

下面用 5,000 张图训练 5 轮 Attention 模型，并在完整验证集评分。`--output` 要用未存在的运行目录。

```bash
RUN=outputs/readme_attention_5k
python scripts/train_experiment_b.py \
  --data data/flickr30k --output "$RUN" --model attention \
  --limit 5000 --epochs 5 --batch-size 16 --seed 42

python scripts/evaluate_baseline.py \
  --data data/flickr30k --checkpoint "$RUN/best.pt" \
  --output "$RUN/evaluation_beam3" --beam-size 3

python scripts/caption_image.py path/to/image.jpg \
  --checkpoint "$RUN/best.pt" --beam-size 3
```

- `--model baseline` 选择全局 CNN–LSTM；`uniform` 用均匀空间权重；`attention` 学习空间加权。`--beam-size 1` 为 Greedy；Beam Search 只支持空间上下文模型（`uniform` / `attention`）。
- 全量训练可设 `--limit 29000 --epochs 20 --patience 4`。恢复时把原训练命令及输出路径原样保留，只加 `--resume`，从 `latest.pt` 衔接；评分使用验证 loss 最低的 `best.pt`。
- `scripts/visualize_attention.py --checkpoint "$RUN/best.pt" --output "$RUN/heatmap"` 为一张验证图输出逐词热力图。热力图是诊断，不是模型判断的因果证明。
- 评估输出在 `metrics.json` 和 `predictions.json`；训练的配置、样本清单和历史在 `config.json`、`manifest.json`、`history.json`。

`siglip-native-grid` 包含 `--attention-gate` 和预训练视觉编码器接入。使用 CLIP 或 SigLIP 时，另运行 `uv pip install -r requirements-clip.txt`；训练用 `--model attention --encoder clip_rn50` 或 `--model attention --encoder siglip_b16`，不要加 `--attention-gate`。SigLIP 默认 `7×7`，加 `--siglip-grid-size 14` 保留原生网格。加载实验 checkpoint 时，请使用支持相应编码器的分支，不要用 `main`。

## 代码入口

| 路径 | 内容 |
| --- | --- |
| `src/data/` | Flickr30k、词表、图像转换和 batch padding |
| `src/models/` | 模型、空间注意力、模型工厂 |
| `src/engine/trainer.py` | 训练和验证循环 |
| `scripts/` | 实验、评估、单图推理和可视化 |
| `tests/` | 数据、训练、解码和评估测试 |
