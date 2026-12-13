# Flickr30k 图像描述生成

给定一张图片，生成一句英文描述。这个课设实现了数据加载、CNN–LSTM 基线、空间注意力、训练与断点续跑、Greedy / Beam Search、评价与注意力可视化。除了 BLEU 和 CIDEr，我们还抽查真实图片，判断描述有没有认错主要人物、动作或场景。

## 从这里开始

| 我要做什么 | 看哪里 |
| --- | --- |
| 阅读或提交报告 | [课程报告](docs/COURSE_REPORT.md)：包含方法、结果、误差分析和引用；提交前补封面信息 |
| 现场演示一张图片 | [演示与提交检查清单](docs/DEMO.md)：下载自训解码器和固定版本 SigLIP 即可，不用重训或准备数据 |
| 从头复现训练 | [复现指南](docs/REPRODUCE.md) · [固定配置](configs/course_final.json) |
| 核对消融和选型过程 | [前期实验](docs/EXPERIMENT_SUMMARY.md) · [后续实验](docs/FOLLOWUP_EXPERIMENTS.md) |

## 主结果与演示版

两者都用冻结的公开预训练 SigLIP ViT-B/16（`14×14`）与项目实现的 Attention/LSTM，Gate 关闭。正式测试与演示使用不同的 checkpoint：

| 用途（Beam 3） | 权重 | 划分 | BLEU-4 | CIDEr |
| --- | --- | --- | ---: | ---: |
| 正式测试 | 初训第 14 轮（预先锁定） | 测试集 1,000 图 | 0.3104 | 0.7076 |
| 现场演示 | 从初训第 14 轮开始，低学习率续训解码器 3 轮 | 验证集 1,014 图 | 0.3378 | 0.7607 |

演示版没跑正式测试。与历史 ResNet50 Attention（Gate 关）相比，SigLIP 的正式测试 BLEU-4 从 `0.2167` 提高到 `0.3104`，CIDEr 从 `0.4360` 提高到 `0.7076`。在另取的 100 张验证图上，匿名 AI 单评审中，无明显大错从 `42/100` 增至 `68/100`，但动作和关系仍是主要错因。没有匹配的 `7×7` 全量实验，不能把提升单独归因于更细的网格。SigLIP 是第三方预训练视觉编码器，不是本项目从零训练的。

## 历史实验分支

| 版本 | 状态 |
| --- | --- |
| `main` | ResNet50 + LSTM 基线、均匀空间上下文、加性注意力；已完成全量训练和验证 |
| `attention-gate` | 已完成 Gate 开关对照，以及两组 Beam 3 的完整测试集评估 |
| 本地 `clip-spatial-encoder` / `siglip-spatial-encoder` | CLIP RN50、SigLIP `7×7` 的 5,000 张图 × 5 轮对照已完成 |
| `siglip-native-grid` | SigLIP 原生 `14×14` 全量训练及 1,000 图正式测试已完成，采用第 14 轮 checkpoint |
| `course-final`（本分支） | 包含最终复现配置、课程报告及后续验证所用的训练与评估代码 |

## 用 uv 复现课设模型

从 [`docs/REPRODUCE.md`](docs/REPRODUCE.md) 获取固定版本的 Flickr30k 标注和图片来源、SHA256，以及复现步骤。私有仓库需要读权限。Linux x86_64 / WSL2 上可从根目录执行：

```bash
uv sync --locked --project repro
uv run --locked --project repro python scripts/reproduce_course.py check
uv run --locked --project repro python scripts/reproduce_course.py smoke --output outputs/course_smoke
# 确认短跑正常后，再显式选择全量复现（不读测试图评分）。
uv run --locked --project repro python scripts/reproduce_course.py full --output outputs/course_reproduction
```

无需项目已有权重；训练会下载并校验固定版本的第三方 SigLIP 编码器。`smoke` 仅确认环境、两阶段训练和评估能跑通，不用于重现全量分数。

## 通用环境与数据（不用锁定环境时）

以下是原来的独立安装方式。GPU 训练需要 CUDA 可用，请安装与本机驱动匹配的 PyTorch 和 torchvision；复现课设配置优先用上面的 `uv.lock`。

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

使用 **29,000 张训练图、1,014 张验证图、1,000 张测试图**，三个划分的图片互不重叠。词表仅从训练集文本建立；验证集用于早停和选 checkpoint；测试集只在模型与解码设置锁定后单独评估。Git 跟踪文件不包含数据、权重或生成产物；自训解码器单独附在私有 Release。可用 `python scripts/inspect_dataset.py --data data/flickr30k` 查看划分、训练词表和一个训练样例。

## 历史 ResNet50 实验：短跑示例（非现场演示）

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

- 单图推理必须显式指定 `--checkpoint`，不会默认使用某个历史模型。
- `--model baseline` 选择全局 CNN–LSTM；`uniform` 用均匀空间权重；`attention` 学习空间加权。`--beam-size 1` 为 Greedy；Beam Search 只支持空间上下文模型（`uniform` / `attention`）。
- 全量训练可设 `--limit 29000 --epochs 20 --patience 4`。常规训练保持参数和输出路径不变，加 `--resume` 可从 `latest.pt` 恢复；评分使用验证 loss 最低的 `best.pt`。下文从其他运行的 `best.pt` 初始化则使用 `--init-checkpoint`，不能同时使用 `--resume`。
- `scripts/visualize_attention.py --checkpoint "$RUN/best.pt" --output "$RUN/heatmap"` 为一张验证图输出逐词热力图。热力图是诊断，不是模型判断的因果证明。
- 评估输出在 `metrics.json` 和 `predictions.json`；训练的配置、样本清单和历史在 `config.json`、`manifest.json`、`history.json`。

## 手动运行两阶段训练

`configs/course_final.json` 记录了超参数、预训练版本及两份 checkpoint 校验值。[复现入口](docs/REPRODUCE.md) 可自动完成下面的阶段。新训练得到的 checkpoint 不要求和原文件的哈希一致。

```bash
uv pip install -r requirements-clip.txt
FULL=outputs/repro_siglip_grid14_full
DEMO=outputs/repro_siglip_grid14_demo

# 阶段一：冻结 SigLIP，只训练描述生成部分。最多 20 轮，耐心 4。
python scripts/train_experiment_b.py \
  --data data/flickr30k --output "$FULL" --model attention \
  --encoder siglip_b16 --siglip-grid-size 14 --limit 29000 \
  --batch-size 16 --seed 42 --epochs 20 --patience 4 \
  --lr .001 --weight-decay .0001 --isolated-data-rng

# 阶段二：继承本次阶段一的最佳权重，重建 AdamW，冻结续训 3 轮。
INIT_SHA=$(sha256sum "$FULL/best.pt" | awk '{print $1}')
python scripts/train_experiment_b.py \
  --data data/flickr30k --output "$DEMO" --model attention \
  --encoder siglip_b16 --siglip-grid-size 14 --limit 29000 \
  --batch-size 16 --seed 42 --epochs 3 --lr .0001 --weight-decay .0001 \
  --isolated-data-rng --init-checkpoint "$FULL/best.pt" --init-checkpoint-sha256 "$INIT_SHA"

python scripts/evaluate_baseline.py \
  --data data/flickr30k --checkpoint "$DEMO/best.pt" \
  --output "$DEMO/evaluation_beam3" --split val --beam-size 3 --max-len 50

python scripts/caption_image.py path/to/image.jpg \
  --checkpoint "$DEMO/best.pt" --beam-size 3
```

如已拥有演示权重，直接使用[演示指南](docs/DEMO.md)，无需重训。SigLIP 的 Gate 或末块解冻是验证对照，不包含在演示模型里。

## 代码入口

| 路径 | 内容 |
| --- | --- |
| `src/data/` | Flickr30k、词表、图像转换和 batch padding |
| `src/models/` | 模型、空间注意力、模型工厂 |
| `src/engine/trainer.py` | 训练和验证循环 |
| `scripts/` | 数据检查、实验、评估、单图推理和可视化 |
| `train.py` | 历史 CNN–LSTM 训练入口，用于兼容旧 checkpoint；新实验用 `scripts/train_experiment_b.py` |
| `tests/` | 数据、训练、解码和评估测试 |
