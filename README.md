# Flickr30k 图像描述生成

输入一张本地图片，输出一句英文描述。课设演示版用冻结的公开预训练 SigLIP ViT-B/16 提取 `14×14` 空间特征，由项目实现并训练的 Attention/LSTM 生成描述（Gate 关，Beam 3）。只做推理不需要 Flickr30k 数据集，也不需要重训。

## 快速上手：生成一张图的描述

下面的运行命令都在下载或解压后的 `image-captioning` 根目录执行（能看到 `README.md` 和 `scripts/`）。如果终端已经在该目录，不需要再执行 `cd`。

### 浏览器拖图演示（推荐）

第一次使用，去 [v1.0.0 发布页](https://github.com/independence-s/image-captioning/releases/tag/v1.0.0)下载 **Source code (zip)** 和 [完整演示权重包](https://github.com/independence-s/image-captioning/releases/download/v1.0.0/flickr30k-v1.0.0-demo-weights.zip)。先解压源码并[安装依赖](#在新机器上准备环境)，再把权重包里的 `flickr30k-course-demo-decoder.safetensors` 和 `model.safetensors` 放在仓库根目录（和本文件同一级）。不需要分别找两份权重，也不用重训或下载 Flickr30k。

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m scripts.caption_web \
  --checkpoint flickr30k-course-demo-decoder.safetensors \
  --siglip-weights model.safetensors
```

等终端打印地址，用 Windows 浏览器打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。直接从文件夹拖入图片，或点击选择，即可预览原图并自动生成英文描述。支持 JPG、PNG、WebP，每张不超过 15 MB、3,600 万像素。换图时复用模型，不用重启。服务只监听本机，不保存上传的图片。终端按 `Ctrl+C` 停止。

已有完整 `.pt` 权重时，可改用 `.venv/bin/python -m scripts.caption_web --checkpoint /path/to/best.pt`。

### 浏览测试集

同一网页点击「测试集浏览」，用「上一张」「下一张」「随机一张」对照原图、模型预测和 5 条人工参考描述。这里展示**最终演示版的 1,000 图补测记录**，不会重新推理，也不会随启动时的 `--checkpoint` 改变。切回「上传图片」或直接拖入图片可继续实时推理。

浏览功能需要以下本地文件，准备好后重启服务：

- `outputs/siglip_grid14_followup/demo_posthoc_test_beam3/predictions.json`：已保存的逐图结果。
- `data/flickr30k/flickr30k-images/`：与记录中文件名对应的 Flickr30k 原图。

没有这些文件仍可使用上传推理。

### 直接运行我们训练好的模型

已有 `.venv` 和完整演示权重时，在仓库根目录运行。把 `IMAGE` 改成你自己的图片路径：

```bash
IMAGE='/path/to/photo.jpg'
HF_HUB_OFFLINE=1 .venv/bin/python scripts/caption_image.py "$IMAGE" \
  --checkpoint outputs/siglip_grid14_followup/lastblock_prep/frozen/best.pt \
  --beam-size 3
```

### 在新机器上准备环境

如果已经下载并解压源码，从下面的 `uv venv` 开始，在仓库根目录执行；否则可以先克隆 `main`。源码包不含权重和示例图片，推理用自己的图片即可。

```bash
git clone --branch main https://github.com/independence-s/image-captioning.git
cd image-captioning
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
```

已有 `.venv` 时只需执行最后一行安装或更新依赖。`requirements.txt` 包含网页、单图推理、训练、评估与测试所需的依赖。用 `.venv/bin/python -m pytest` 运行测试。日常推理使用 `timm==1.0.32`，有 CUDA 就用 GPU，否则用 CPU。要复现原实验，请用 `uv sync --locked --project repro` 创建单独的 `repro/.venv`（锁定 `timm==1.0.19`），实验配置见 [configs/course_final.json](configs/course_final.json)。

### 已有完整 checkpoint

在仓库根目录运行，把 `CKPT` 和 `IMAGE` 改成实际路径。如果用的是 Release 的权重包，直接看下一节。在 WSL 下，Windows 的 `D:\Photos\my photo.jpg` 对应 `/mnt/d/Photos/my photo.jpg`。

```bash
PYTHON=.venv/bin/python
CKPT=outputs/siglip_grid14_followup/lastblock_prep/frozen/best.pt
IMAGE='/path/to/my photo.jpg'

HF_HUB_OFFLINE=1 "$PYTHON" scripts/caption_image.py "$IMAGE" \
  --checkpoint "$CKPT" --beam-size 3
```

终端会打印一句英文。上面是原演示 checkpoint 的本地路径，Git 不包含此文件；自己复现训练时可改用 `outputs/course_reproduction/demo/best.pt`。完整 checkpoint 已包含视觉权重，不必另下载 SigLIP。

### 没有完整 checkpoint：使用发行版

把上面的完整权重包解压到仓库根目录，可执行 `sha256sum -c SHA256SUMS` 校验两个权重文件。把 `IMAGE` 改成自己的图片路径，即可离线运行：

```bash
PYTHON=.venv/bin/python
IMAGE='/path/to/my photo.jpg'

HF_HUB_OFFLINE=1 "$PYTHON" scripts/caption_image.py "$IMAGE" \
  --checkpoint flickr30k-course-demo-decoder.safetensors \
  --siglip-weights model.safetensors --beam-size 3
```

## 实验结果

**和最初的 ResNet50 模型相比，最终演示版生成的描述更接近人工参考。** 我们让三个版本给同一批 1,000 张 Flickr30k 测试图各写一句英文描述，再和每张图的 5 条人工描述比较。三个版本都用 Beam 3 生成句子。

| 模型版本（同一批 1,000 张测试图） | BLEU-4 | CIDEr |
| --- | ---: | ---: |
| ResNet50 + 空间注意力 + LSTM：换用 SigLIP 之前的对照版本 | 0.2167 | 0.4360 |
| SigLIP + 空间注意力 + LSTM：初次训练选出的第 14 轮 | 0.3104 | 0.7076 |
| **最终演示版：从第 14 轮接着训练解码器 3 轮** | **0.3295** | **0.7400** |

BLEU-4 看生成句子和人工描述有多少用词及短语重合；CIDEr 更重视多条人工描述中一致出现、且能区分这张图的词和短语。两项指标都是越高越好。可以在网页的「测试集浏览」里对照原图、模型预测和人工描述。
