# 复现课设演示模型（Linux / WSL2）

本指南用固定配置重训 **SigLIP `14×14` + Attention/LSTM**：冻结视觉编码器、Gate 关，先全量训练，再用最佳权重低学习率续训解码器 3 轮。无需本项目已有 checkpoint；首次运行会下载固定 revision 的第三方预训练 SigLIP 权重，并核对 SHA256。仓库不含 Flickr30k 图片或实验权重。

## 1. 取得代码与安装环境

仓库是私有的。先由仓库所有者给复现者读权限，再使用自己的 GitHub 身份克隆。以下命令从仓库根目录执行：

```bash
git clone --branch course-final https://github.com/independence-s/image-captioning.git
cd image-captioning
uv sync --locked --project repro
uv run --locked --project repro python -m pytest
```

`repro/.python-version` 固定 Python 3.12.12，`repro/uv.lock` 固定依赖（包括 CUDA 13.2 版 PyTorch 2.15.0 和 torchvision 0.29.2）。复现环境仅支持 **Linux x86_64**（包括 WSL2）；需要兼容 CUDA 13.2 的 NVIDIA 驱动。原实验使用 RTX 4060 Laptop GPU（8 GiB），驱动 616.56，参考环境见 [`configs/course_final.json`](../configs/course_final.json)。其他平台不保证能直接用此锁文件。首次装 CUDA 依赖需下载数 GB；建议在本地磁盘留至少 20 GB 给环境、数据与 checkpoint。

## 2. 准备 Flickr30k

自行按 [Flickr30k 数据来源和使用条款](https://shannon.cs.illinois.edu/DenotationGraph/) 准备图片。下方是原实验使用的**第三方镜像**，不代表图片可任意再分发。图像归档约 4.44 GB。必须使用相同的 `dataset_flickr30k.json`；不要用其他格式的标注重新随机划分。如已合法获得图片，可直接放到 `data/flickr30k/flickr30k-images/`，不必重复下载归档。

```bash
mkdir -p data/flickr30k
DATA=data/flickr30k
BASE=https://huggingface.co/datasets/cjc/flickr30k/resolve/5cd04e71affaa3b289d9f545b386d06338aa337c
curl -fL --retry 3 "$BASE/dataset_flickr30k.json" -o "$DATA/dataset_flickr30k.json"
printf '%s  %s\n' db779ee2c5df40c25ff0eebeca464f6124b620cc4a9398650aea71fd1b53d4af "$DATA/dataset_flickr30k.json" | sha256sum -c -

# 仅在没有图片时下载并解包；校验成功后才解压。
curl -fL --retry 3 -C - "$BASE/flickr30k-images.tar" -o "$DATA/flickr30k-images.tar"
printf '%s  %s\n' 36eebdfe1721a9475f6846954c334cfbdc9d25fb3ee03a3c5aed8ca552e1d123 "$DATA/flickr30k-images.tar" | sha256sum -c - && tar --no-same-owner -xf "$DATA/flickr30k-images.tar" -C "$DATA"
```

最终要求 `data/flickr30k/dataset_flickr30k.json` 和 `data/flickr30k/flickr30k-images/*.jpg`。图片目录可包含未被标注引用的图片；脚本只使用标注中的图片。其他路径用 `--data /path/to/flickr30k` 指定。

## 3. 先检查，再训练

```bash
# 默认只检查：标注 SHA256、三个划分、5 条参考句、图片文件存在且非空、依赖和 CUDA。
uv run --locked --project repro python scripts/reproduce_course.py check

# 可选：每阶段用 32 张训练图、训练 1 轮，再对完整验证集评分。
uv run --locked --project repro python scripts/reproduce_course.py smoke --output outputs/course_smoke

# 全量复现：在全量训练集上最多 20 轮（早停耐心 4），再冻结续训 3 轮。
uv run --locked --project repro python scripts/reproduce_course.py full --output outputs/course_reproduction
```

输出目录必须是新的。`initial/` 和 `demo/` 保存两阶段配置、训练历史与权重；`validation_beam3/` 保存分数和逐图预测；根目录保存阶段日志与预检结果。`smoke` 只验证流程，不应和全量分数比较。预检会检查测试集文件存在，但训练和推理不会打开测试图进行评分。

单图演示必须用 `--checkpoint` 指定权重，例如本次全量复现的 `demo/best.pt`：

```bash
uv run --locked --project repro python scripts/caption_image.py path/to/image.jpg \
  --checkpoint outputs/course_reproduction/demo/best.pt --beam-size 3
```

## 4. 怎样算复现成功？

先确认使用相同标注、划分、训练协议及冻结配置，验证集输出 `split=val`、`images=1014`、`beam_size=3`。原演示版的参考值为验证 BLEU-4 **0.3378**、CIDEr **0.7607**。重复训练没有测出跨机器误差范围；别要求 checkpoint 哈希或小数逐位相同，也别把短跑分数和原值比较。GPU、驱动及 CUDA 运算差异可能影响训练曲线与最佳轮次；若差异明显，先核对版本、数据哈希、训练轮次和解码协议。配置中的 checkpoint SHA256 用来识别**原文件**，不是新训练的通过条件。

原第 14 轮权重的 1,000 图正式测试成绩只属于报告中的锁定版本，不算到本次重训或续训权重名下。方法与实验口径见 [课程报告](COURSE_REPORT.md)。
