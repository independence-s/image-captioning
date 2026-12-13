# 课设演示与提交检查清单

现场任务：输入一张本地照片，用 **冻结 SigLIP `14×14` + Attention/LSTM（Gate 关）** 生成一句英文描述。用演示版 checkpoint 和 **Beam 3**；不在现场训练、跑正式测试或下载依赖。

## 1. 演示前准备

- **代码和环境**：提前拿到私有仓库的读权限，检出 `course-final`。按[复现指南](REPRODUCE.md#1-取得代码与安装环境)创建本地环境；已有匹配环境也可直接用。演示前在同一台机器、同一个终端试跑一次。
- **演示权重**：原版路径是 `outputs/siglip_grid14_followup/lastblock_prep/frozen/best.pt`，不随仓库分发。已有原版可用 `sha256sum` 核对[配置中的 `checkpoints.course_demo.sha256`](../configs/course_final.json)。只有代码时，按[复现指南](REPRODUCE.md)训练自己的 `outputs/course_reproduction/demo/best.pt`；新权重不要求与原版哈希相同，也不能直接套用原版分数。`smoke` 的权重只验证流程，不是正式演示权重。
- **图片**：准备两三张自己拍的或有权展示的本地图片。选一张主体和动作清楚的图，再准备一张关系较复杂的图。不要拿正式测试集图当现场样例，不上传图片。提前本地保存一条实际生成的描述作为现场超时备用，展示时明确它是预跑结果。

## 2. 现场运行

从仓库根目录执行。先把 `CKPT` 和 `IMAGE` 指向你实际使用的文件；引号不要删，文件名含空格或括号也能读。Windows 的 `D:\Photos\my photo (1).jpg` 在 WSL 里写作 `/mnt/d/Photos/my photo (1).jpg`。

```bash
PYTHON=repro/.venv/bin/python  # 或替换成已装好依赖的 Python
CKPT=outputs/course_reproduction/demo/best.pt
IMAGE='/path/to/my photo (1).jpg'

HF_HUB_OFFLINE=1 "$PYTHON" scripts/caption_image.py "$IMAGE" \
  --checkpoint "$CKPT" --beam-size 3
```

有可用的 CUDA 就会用 GPU，否则用 CPU。每次启动单图命令都会加载模型，GPU 也不能省掉加载和首次初始化；别用预热后的单次推理耗时承诺现场端到端速度。推理完终端会打印一句英文。单图演示不用 Flickr30k 数据目录。

## 3. 答辩怎么讲

1. **任务和设计**：输入图片，输出英文句子。用第三方公开预训练的 SigLIP 提取空间特征，由项目实现的 Attention/LSTM 生成描述；视觉编码器不是从零训练的。
2. **结果**：按[课程报告](COURSE_REPORT.md)区分两组数字。正式测试是锁定的初训第 14 轮权重：1,000 图 BLEU-4 `0.3104`、CIDEr `0.7076`；原演示版是低学习率续训 3 轮后的权重：1,014 张验证图 BLEU-4 `0.3378`、CIDEr `0.7607`，没跑正式测试。它们不是准确率，也不是跨划分的续训提升量。
3. **现场判读**：生成后先看主体是什么、谁在做什么、与谁或什么发生关系。复杂图说错时可以直接指出；少量现场样例不是新的准确率，也不能替代报告里的实验。

## 4. 提交前确认

- [ ] 课程报告填好课程、姓名/学号、指导教师、日期；按课程要求注明实际分工和 AI 协助。
- [ ] 报告或提交页面指向私有仓库的 `course-final`；老师或助教有权限打开。
- [ ] 实际执行一次上面的演示命令，核对显式 checkpoint、Beam 3 和本地照片路径。
- [ ] 提交只含代码、配置和文档，不包含模型权重、数据、照片或本地运行产物。
