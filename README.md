# Flickr30k 图像描述生成

输入一张本地图片，输出一句英文描述。课设演示版用冻结的公开预训练 SigLIP ViT-B/16 提取 `14×14` 空间特征，由项目实现并训练的 Attention/LSTM 生成描述（Gate 关，Beam 3）。只做推理不需要 Flickr30k 数据集，也不需要重训。

## 快速上手：生成一张图的描述

下面的运行命令都在下载或解压后的 `image-captioning` 根目录执行（能看到 `README.md` 和 `scripts/`）。如果终端已经在该目录，不需要再执行 `cd`。

### 浏览器拖图演示（推荐）

环境和演示权重准备好后，运行：

```bash
.venv/bin/python -m scripts.caption_web
```

等终端打印地址，用 Windows 浏览器打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。直接从文件夹拖入图片，或点击选择，即可预览原图并自动生成英文描述。支持 JPG、PNG、WebP，每张不超过 15 MB、3,600 万像素。换图时复用模型，不用重启。服务只监听本机，不保存上传的图片。终端按 `Ctrl+C` 停止。

新机器先按下方说明安装环境和准备权重。若使用发行版，启动命令末尾加 `--checkpoint flickr30k-course-demo-decoder.safetensors --siglip-weights model.safetensors`；其他完整权重只需加 `--checkpoint /path/to/best.pt`。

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

克隆私有仓库的 `main` 分支。Git 不含训练权重和示例图，请准备自己的图片；没有完整 `.pt` 时使用下方的发行版。

```bash
git clone --branch main https://github.com/independence-s/image-captioning.git
cd image-captioning
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
```

已有 `.venv` 时只需执行最后一行安装或更新依赖。`requirements.txt` 包含网页、单图推理、训练、评估与测试所需的依赖。用 `.venv/bin/python -m pytest` 运行测试。日常推理使用 `timm==1.0.32`，有 CUDA 就用 GPU，否则用 CPU。要复现原实验，请用 `uv sync --locked --project repro` 创建单独的 `repro/.venv`（锁定 `timm==1.0.19`），实验配置见 [configs/course_final.json](configs/course_final.json)。

### 已有完整 checkpoint

在仓库根目录运行，把 `CKPT` 和 `IMAGE` 改成实际路径。如果只有私有 Release 的解码器，没有完整 `.pt`，直接看下一节。在 WSL 下，Windows 的 `D:\Photos\my photo.jpg` 对应 `/mnt/d/Photos/my photo.jpg`。

```bash
PYTHON=.venv/bin/python
CKPT=outputs/siglip_grid14_followup/lastblock_prep/frozen/best.pt
IMAGE='/path/to/my photo.jpg'

HF_HUB_OFFLINE=1 "$PYTHON" scripts/caption_image.py "$IMAGE" \
  --checkpoint "$CKPT" --beam-size 3
```

终端会打印一句英文。上面是原演示 checkpoint 的本地路径，Git 不包含此文件；自己复现训练时可改用 `outputs/course_reproduction/demo/best.pt`。完整 checkpoint 已包含视觉权重，不必另下载 SigLIP。

### 没有完整 checkpoint：使用发行版

将 [私有 Release 的自训解码器](https://github.com/independence-s/image-captioning/releases/tag/course-demo-decoder-v1) `flickr30k-course-demo-decoder.safetensors`（约 59.6 MB）和[固定版本的第三方 SigLIP 权重](https://huggingface.co/timm/vit_base_patch16_siglip_224.v2_webli/resolve/4c3661e5ac879a276ddc5ddc6d3f0ecc78fd5d82/model.safetensors) `model.safetensors`（约 372 MB）放在仓库根目录。两份文件都要校验；成功后可离线运行：

```bash
PYTHON=.venv/bin/python
IMAGE='/path/to/my photo.jpg'

if sha256sum -c <<'EOF'
305ca26dbff37e768561b9b745b03921417f32c4b1f22a35942dc57fbc9bf2e8  flickr30k-course-demo-decoder.safetensors
9106b0d8d9d02ea90fc3571fffd1557cf444736f695ee40b1e57c856bc3d9494  model.safetensors
EOF
then
  HF_HUB_OFFLINE=1 "$PYTHON" scripts/caption_image.py "$IMAGE" \
    --checkpoint flickr30k-course-demo-decoder.safetensors \
    --siglip-weights model.safetensors --beam-size 3
fi
```

## 实验结果

| 权重（均用 Beam 3） | 评分划分 | BLEU-4 | CIDEr |
| --- | --- | ---: | ---: |
| 初训第 14 轮，测试前锁定 | 1,000 张测试图 | 0.3104 | 0.7076 |
| 演示版，冻结编码器后续训解码器 3 轮 | 1,014 张验证图 | 0.3378 | 0.7607 |
| 同一演示版（选定后补测） | 1,000 张测试图 | 0.3295 | 0.7400 |
