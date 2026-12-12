# Flickr30k 图像描述生成

给定一张图片，生成一句英文描述。这个课设实现了数据加载、CNN–LSTM 基线、空间注意力、训练与断点续跑、Greedy / Beam Search、评价与注意力可视化。除了 BLEU 和 CIDEr，我们还抽查真实图片，判断描述有没有认错主要人物、动作或场景。

课程提交草稿见 [课程报告](docs/COURSE_REPORT.md)。实验细节见 [实验总结](docs/EXPERIMENT_SUMMARY.md) 和 [后续实验](docs/FOLLOWUP_EXPERIMENTS.md)。

## 当前进度

| 版本 | 状态 |
| --- | --- |
| `main` | ResNet50 + LSTM 基线、均匀空间上下文、加性注意力；已完成全量训练和验证 |
| `attention-gate` | 已完成 Gate 开关对照，以及两组 Beam 3 的完整测试集评估 |
| 本地 `clip-spatial-encoder` / `siglip-spatial-encoder` | CLIP RN50、SigLIP `7×7` 的 5,000 张图 × 5 轮对照已完成 |
| `siglip-native-grid` | SigLIP 原生 `14×14` 全量训练及 1,000 图正式测试已完成，采用第 14 轮 checkpoint |
| `course-final`（本分支） | 包含最终复现配置、课程报告及后续验证所用的训练与评估代码 |

**全量验证结果**：与历史 ResNet50 Attention（Gate 关）相比，SigLIP `14×14` 的 Beam 3 BLEU-4 从 `0.2211` 到 `0.3257`，CIDEr 从 `0.4522` 到 `0.7178`。在随机抽取的 100 张验证图上，匿名 A/B 的 AI 单评审中，无明显大错从 `42/100` 增至 `68/100`。该验证对照没有匹配的 `7×7` 全量结果，不能单独归因于网格变细。随后锁定第 14 轮 checkpoint 和 Beam 3，在独立的 1,000 张测试图上得到 BLEU-4 `0.3104`、CIDEr `0.7076`；测试结果不用于调参。

**课设最终模型（演示版）**：SigLIP 原生 `14×14` + Attention/LSTM，关闭 Gate、冻结视觉编码器，从原第 14 轮 checkpoint 继续训练解码器 3 轮。选用 `outputs/siglip_grid14_followup/lastblock_prep/frozen/best.pt`，用 Beam 3 解码。在 1,014 张验证图上，BLEU-4 为 `0.3378`、CIDEr 为 `0.7607`。这份权重未跑正式测试，不沿用上面的测试分数。

**后续结论**：与 BLIP large 的 100 图盲测中，原第 14 轮模型无明显大错为 `67/100` 对 `65/100`，BLIP 更常说对主要动作。开 Gate 与末块解冻均未带来一致收益。

**这里的 SigLIP 是公开预训练的视觉 Transformer，不是本项目从零实现或训练的。** 项目里的 Attention + LSTM 解码器负责生成句子。主模型冻结视觉编码器；仅在末块解冻对照中更新其最后一个视觉块。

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

使用 **29,000 张训练图、1,014 张验证图、1,000 张测试图**，三个划分的图片互不重叠。词表仅从训练集文本建立；验证集用于早停和选 checkpoint；测试集只在模型与解码设置锁定后单独评估。仓库不包含数据、权重或生成产物。可用 `python scripts/inspect_dataset.py --data data/flickr30k` 查看划分、训练词表和一个训练样例。

## 快速运行：ResNet50 基线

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

如已拥有本项目选定的 checkpoint，可直接用于最后一条命令，无需重训。SigLIP 的 Gate 或末块解冻是验证对照，不包含在演示模型里。正式测试默认不运行，也不把续训版的验证分数当成测试分数。

## 代码入口

| 路径 | 内容 |
| --- | --- |
| `src/data/` | Flickr30k、词表、图像转换和 batch padding |
| `src/models/` | 模型、空间注意力、模型工厂 |
| `src/engine/trainer.py` | 训练和验证循环 |
| `scripts/` | 数据检查、实验、评估、单图推理和可视化 |
| `train.py` | 历史 CNN–LSTM 训练入口，用于兼容旧 checkpoint；新实验用 `scripts/train_experiment_b.py` |
| `tests/` | 数据、训练、解码和评估测试 |
