# 基于视觉编码器与空间注意力的 Flickr30k 图像描述生成

| 课程 | 姓名 / 学号 | 指导教师 | 日期 |
| --- | --- | --- | --- |
| 待填写 | 待填写 | 待填写 | 待填写 |

## 摘要

本课设以单张图片为输入，生成一句英文描述。首先实现 ResNet50–LSTM 基线和空间注意力解码器，再比较注意力门控、预训练视觉编码器及续训策略。实验使用 Flickr30k 的 29,000 张训练图、1,014 张验证图和 1,000 张测试图。与历史 ResNet50 Attention（Gate 关）相比，锁定的 SigLIP `14×14` 模型在完整测试集上将 Beam 3 BLEU-4 从 0.2167 提高到 0.3104，CIDEr 从 0.4360 提高到 0.7076。另对同一批 100 张验证图匿名判读，无明显大错由 42 张增至 68 张；25 张 SigLIP 明显错误中，18 张首先错在动作或关系。与 BLIP large 的另一批 100 图对照中，两者无大错数接近，但 BLIP 更常说对主要动作。门控和视觉末块解冻均未产生一致收益。课设演示采用冻结 SigLIP、关闭 Gate、低学习率续训解码器 3 轮的版本，验证集 BLEU-4 为 0.3378、CIDEr 为 0.7607；该权重未进行正式测试。

**关键词：** 图像描述生成；Flickr30k；SigLIP；空间注意力；错误分析

## 1. 任务与目标

输入一张自然场景图片，输出一条简短英文描述。系统需要识别主要主体、动作及其关系，而不是只列出物体。例如，认出「狗」「人」「雪橇」仍不够：把「狗拉雪橇」说成「人拉雪橇」会改变整句话的意思。报告因此同时讨论两个问题：换用视觉编码器能否提高自动分数；同一批图上，描述是否更少认错主体、动作和关键物体。

课设完成了标注与词表处理、模型接入、训练与断点恢复、Greedy / Beam Search、单图推理、注意力热力图和可复算评估。ResNet50、CLIP 和 SigLIP 的视觉网络及预训练权重来自第三方；项目主要实现的是描述生成部分及其对照实验，并非从零训练视觉网络。

## 2. 数据与实验协议

采用 Flickr30k [1] 的 Karpathy 风格划分标注 [2]，以标注文件 `split` 字段为准。文件名核查确认三组互不重叠。

| 划分 | 图像数 | 用途 |
| --- | ---: | --- |
| 训练集 | 29,000 | 建词表、更新参数；短跑固定抽取其中 5,000 张 |
| 验证集 | 1,014 | 早停、确定最佳 checkpoint、模型对照和实图审核 |
| 测试集 | 1,000 | 对预先锁定的模型和解码配置做独立评分，不用于调参 |

每图有 5 条人工参考描述。训练时随机选择其中一条；评分用全部 5 条原始描述，不做 `<unk>` 替换。词表只从完整训练划分的文本建立，最低词频为 5；全量模型词表含特殊符号共 7,399 项。输入统一为 `224×224`，对照组不使用随机翻转，各编码器采用对应的归一化。

主要全量对照使用种子 42、batch 16、AdamW、学习率 `1e-3`、权重衰减 `1e-4`，最多 20 轮；验证 loss 连续 4 轮未创新低就停止，保留最佳轮权重。硬件为 NVIDIA GeForce RTX 4060 Laptop GPU；主要实验使用 Python 3.12、PyTorch 和 torchvision。正式测试前固定 checkpoint、Beam 3 与 50 token 上限。该测试划分此前曾用于历史 ResNet50 评估和少量探索，不能称为整个课设中从未查看的划分；这些分数没有用于后续 Gate、解冻或延长续训的选型。

## 3. 模型与实现

### 3.1 视觉编码与空间特征

全局 CNN–LSTM 基线使用 ImageNet 预训练的 ResNet50 [3]，以整图特征初始化 LSTM。空间基线去掉全局池化，让解码器能够使用空间位置。均匀上下文对位置平均加权；加性注意力则按每个生成步重新计算权重，设计参考 *Show, Attend and Tell* [4]。CLIP RN50 [5] 和 SigLIP ViT-B/16 [6] 作为替换视觉编码器的对照。

SigLIP 视觉分支在 `224×224` 输入上输出 `14×14×768` 的 patch 特征。短跑的 `7×7` 版先将相邻 `2×2` 特征平均，便于和 ResNet50 在 49 个位置上对照；原生 `14×14` 版不做汇聚，保留 196 个位置。两版都把通道从 768 零填充到 2,048，保持解码器输入维数一致，不引入投影层参数。**这不等于把 LSTM 换成 Transformer**：SigLIP 只负责得到图像特征，仍由 LSTM 逐词生成描述。

### 3.2 解码、门控和训练

对第 `t` 步，以前一时刻的 LSTM 隐状态 `h_(t−1)` 为查询，对各图像位置 `v_i` 计算加性注意力，再汇总为 `c_t = Σ_i α_(t,i) v_i`。门控消融在这一步增加 `g_t = sigmoid(W_g h_(t−1) + b_g)`，以逐通道乘法将 `c_t` 缩放后送入 LSTM。门控本身新增 1,050,624 个参数。无门控版本直接使用 `c_t`。

训练时输入真实前文预测下一词，以忽略 PAD 的词级交叉熵优化；常规实验只更新词嵌入、Attention、LSTM 和词表预测层等解码参数。推理时输入模型自己生成的词，Greedy 每步选当前最可能的词；Beam 3 保留 3 条候选并累加 token 的对数概率，不做长度归一化，遇 EOS 停止或最多生成 50 个 token。可视化热力图用于诊断注意力分布，不能作为预测依据的因果证明。

## 4. 度量与对照设计

- **自动指标**：使用词级验证 loss、BLEU-1～4 [7] 和 CIDEr [8]。评分用 `pycocoevalcap==1.2`，两组统一用项目的小写正则 tokenizer（保留标点，非 COCO PTB），分数按实现原尺度记录，不乘 100。BLEU 和 CIDEr 衡量与参考句的相似度，不是准确率。
- **匿名实图审核**：两组用相同图片，逐图打乱 A/B 标签，保存判读后才揭晓模型身份。主体、主要动作或关系、场景、关键物体明显说错或编造则失败；不要求说出全部次要细节。不确定单列。另判主要动作是否说对，无明确可判定动作的图不进入动作指标分母。每张图只做一次独立 AI 评级，未做人类多评审一致性检验。
- **对照层次**：空间上下文、Gate 和续训对照用于检验具体改动；不同预训练编码器以及 BLIP 的模型结构、数据或训练预算不同，只能比较整套配置，不能作为单因素消融。早期全局 CNN–LSTM 使用不同的数据随机数实现，仅供背景比较。

## 5. 实验结果

### 5.1 从 ResNet50 基线到空间注意力

| 模型与解码（1,014 张验证图） | BLEU-4 | CIDEr |
| --- | ---: | ---: |
| 全局 CNN–LSTM · Greedy | 0.1802 | 0.3579 |
| 均匀空间上下文 · Greedy | 0.2015 | 0.4112 |
| 学习式空间注意力 · Greedy | 0.1928 | 0.4112 |
| 均匀空间上下文 · Beam 3 | 0.2257 | 0.4380 |
| 学习式空间注意力 · Beam 3 | 0.2211 | 0.4522 |

Greedy 下，均匀上下文和学习式注意力的 CIDEr 几乎相同；Beam 3 提高了两者的 CIDEr。学习式注意力在 Beam 3 下的 CIDEr 较高，但 BLEU-4 较低，不能写成「注意力全面胜过均匀加权」。ResNet50 的 Gate 开关实验也出现指标排序不一致：Gate 降低验证 loss（3.0604 → 3.0275），但降低 Beam 3 验证 CIDEr（0.4522 → 0.4403）。历史正式测试 CIDEr 排序相反（0.4360 → 0.4547），没有据此更换预先锁定的主模型。

### 5.2 视觉编码器短跑与全量验证

短跑固定 5,000 张训练图、5 轮、种子 42 和同一解码器初始化，三组皆 Gate 关。表中的 SigLIP 短跑为 `7×7` 汇聚版。

| 编码器短跑 | 最佳验证 loss | Beam 3 BLEU-4 | Beam 3 CIDEr | 24 图无大错 | 24 图主要动作正确 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet50 | 3.6100 | 0.1731 | 0.3121 | 8 | 5 |
| CLIP RN50 | 3.5710 | 0.1861 | 0.3154 | 7 | 2 |
| SigLIP `7×7` | 3.5357 | 0.2238 | 0.4821 | 9 | 5 |

SigLIP 短跑的自动分数领先，但小样本上不能断言明显更少犯大错。随后对原生 `14×14` 做全量训练。与历史全量 ResNet50 Attention 比较，训练清单、可训练参数数目（14,870,503）、解码器初始化和预算匹配。ResNet50 第 14 轮早停、第 10 轮最佳，SigLIP 第 18 轮早停、第 14 轮最佳。后续 SigLIP Gate 实验第 17 轮早停、第 13 轮最佳。

| 全量模型（1,014 张验证图） | 最佳验证 loss | Greedy BLEU-4 | Greedy CIDEr | Beam 3 BLEU-4 | Beam 3 CIDEr |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet50 Attention，Gate 关 | 3.0604 | 0.1928 | 0.4112 | 0.2211 | 0.4522 |
| SigLIP `14×14`，Gate 关 | 2.8437 | 0.2973 | 0.6747 | 0.3257 | 0.7178 |
| SigLIP `14×14`，Gate 开 | 2.8622 | 0.2934 | 0.6776 | 0.3149 | 0.7033 |

改变编码器也改变了预训练、有效通道宽度和归一化。`7×7` 全量运行在首轮结束前停止，没有可匹配 checkpoint。因此，表中的增益是 **SigLIP 配置相对 ResNet50 的整体增益**，不是已单独证明的 `14×14` 网格收益。

![图 1：全量训练与低学习率续训的验证 loss 曲线](figures/course_validation_loss.svg)

图 1：左图为全量训练，右图为从 Gate 关 SigLIP 第 14 轮权重开始后的续训；两图横轴分别为各自的轮次，纵轴范围不同。右图虚线从已有第 3 轮接续，最佳出现在第 5 轮，第 9 轮触发早停。

### 5.3 完整 1,000 图正式测试

这是**原始全量训练的第 14 轮、Gate 关 SigLIP**，并非最后演示用的续训版。历史对照是第 10 轮 ResNet50 Attention（Gate 关），使用相同 1,000 张图、相同参考和相同 Beam 3 协议。

| Beam 3 指标 | 历史 ResNet50 | 锁定 SigLIP `14×14` | SigLIP − ResNet50 |
| --- | ---: | ---: | ---: |
| BLEU-1 | 0.6724 | 0.7516 | +0.0793 |
| BLEU-2 | 0.4600 | 0.5629 | +0.1029 |
| BLEU-3 | 0.3155 | 0.4191 | +0.1036 |
| BLEU-4 | 0.2167 | 0.3104 | +0.0937 |
| CIDEr | 0.4360 | 0.7076 | +0.2716 |

差值按未四舍五入的分数计算。在这个测试划分上，SigLIP 的五项自动指标均提高；实图大错率则由下文的验证样本审核，不把 BLEU/CIDEr 当作语义准确率。

### 5.4 三组独立的 100 图实图审核

每行代表**独立抽取的一批验证图**，只在同行内配对比较。BLIP 为公开的 Salesforce BLIP large caption [9]，用官方权重本地推理，不加文本提示，Beam 3；它的图像描述微调使用 COCO，训练预算与本项目不同。

| 同图对照（左 → 右） | 无明显大错 | 有明显大错 | 不确定 | 主要动作正确 |
| --- | ---: | ---: | ---: | ---: |
| 历史 ResNet50 → 锁定 SigLIP | 42 → **68** | 52 → 25 | 6 → 7 | 32/88 → **51/88** |
| 锁定 SigLIP → BLIP large | 67 → 65 | 28 → 24 | 5 → 11 | 55/92 → **62/92** |
| SigLIP Gate 关 → Gate 开 | 66 → 68 | 23 → 26 | 11 → 6 | 69/96 → 66/96 |

ResNet50 对照中，34 张仅 SigLIP 通过，8 张仅 ResNet50 通过，支持这批图上的实图改善；BLIP 对照的无大错通过数相近，BLIP 在这批图上多说对 7 个主要动作，但不确定项也更多，不能据此作整体排名。对 SigLIP 加 Gate 后，无大错多 2 张，但显著错误计数也多 3 张，主要动作少对 3 张；这与 Beam 3 自动分数的下降一致表明**没有稳定改善的证据**，不是证明门控在所有条件下无效。

### 5.5 解码器续训、末块解冻与延长预算

均从 Gate 关 SigLIP 第 14 轮最佳权重开始，使用 29,000 张训练图。前两组各训 3 轮，重新建立 AdamW，解码器学习率 `1e-4`。解冻组只额外训练最后一个视觉 Transformer block，学习率 `1e-5`，其余部分不动。延长组恢复冻结 3 轮版的优化器和随机状态，从续训第 4 轮继续，设上限 20 轮、耐心 4；第 9 轮早停，最低验证 loss 在第 5 轮。

| 续训方案（1,014 张验证图） | 最佳续训轮次 | 验证 loss | Beam 3 BLEU-4 | Beam 3 CIDEr |
| --- | ---: | ---: | ---: | ---: |
| 冻结编码器，固定续训 3 轮（演示版） | 3 | 2.8226 | 0.3378 | 0.7607 |
| 解冻末块，固定续训 3 轮 | 3 | 2.8266 | 0.3318 | 0.7651 |
| 冻结编码器，延长续训并早停 | 5 | 2.8154 | 0.3295 | 0.7656 |

两种 3 轮续训的 CIDEr 都高于起点的 0.7178。解冻组比匹配的冻结对照多出约 709 万可训练参数，但只得到小幅 CIDEr 增益，BLEU-4 和 loss 变差。冻结版延长到最佳第 5 轮以后，CIDEr 也只略升而 BLEU-4 下降。**续训结果没有新的测试集评分或实图盲审支持。** 因此仍选冻结 3 轮版作为课设演示，用原第 14 轮锁定版报告正式测试分数。

## 6. 错误分析

复查 ResNet50–SigLIP 100 图审核里全部 **25 个 SigLIP 明显大错**，给每张图一个首要类别：动作或关系 18、关键物体 4、主体 2、场景 1。这是在“已经判错”的条件下做错误分类，不是随机样本的大错发生率。

| 审核图编号 | 图中实际情况 | 原第 14 轮 SigLIP 输出（原句） | 分析 |
| --- | --- | --- | --- |
| 77 | 两个孩子在蹦床上跳 | `two children are jumping on a trampoline .` | 主体和动作说对；ResNet50 误写为一个男孩爬绳。 |
| 28 | 一人给另一人理发 | `a man is getting his haircut by another man .` | 说对了两人的关系；ResNet50 误写成男子抱婴儿。 |
| 8 | 狗拉雪橇载人 | `a man in a blue jacket is pulling a dog sled .` | 认出了人和雪橇，但把施事者说反。 |
| 17 | 女子在演奏大提琴 | `a woman plays the violin .` | 演奏动作正确，关键物体类别错误。 |
| 27 | 一位选手在打冰壶 | `a woman playing hockey .` | 混淆外观相关的两种冰上运动，两模型都错。 |
| 99 | 一人背着另一人 | `a woman in a black jacket and a man in a black jacket are sitting on the ground .` | 识别了人物及服装，却把关键互动写成静态坐姿。 |

发现的首要问题是「谁在对谁做什么」，而不只是「物体叫什么」。这提示后续应按动作关系、多主体和相近类物体设置评估子集；仅凭这些例子不能确定错误究竟来自视觉编码、注意力汇总、解码器还是训练参考句的覆盖不足。

## 7. 最终选型与局限

**课设演示模型**为 **SigLIP ViT-B/16 原生 `14×14` + Attention/LSTM**，Gate 关、视觉编码器冻结。解码器在全部 29,000 张训练图上训练并取得第 14 轮最佳权重，再用低学习率续训 3 轮。演示权重是 `outputs/siglip_grid14_followup/lastblock_prep/frozen/best.pt`，Beam 3；正式测试权重是 `outputs/siglip_b16_grid14_full_seed42/siglip_b16/best.pt`。两者是不同文件，分数不互用。

本实验支持两条结论：在固定的 Flickr30k 划分上，SigLIP 整体配置相较历史 ResNet50 明显提高了本文报告的自动分数，并在 100 图匿名审核中减少明显错误；Gate、末块解冻及更长续训没有带来一致收益。这里的“提高”指观察到的幅度，不意味着已通过多种子统计检验。仍有以下限制：

1. 主要实验只跑种子 42；盲审是小样本 AI 判读，未做多位人工评审，不能外推出整体大错率或用户满意度。
2. 没有匹配的 SigLIP `7×7` 全量对照，不能单独分离网格分辨率影响。预训练语料中是否存在与 Flickr30k 重叠或近重复的图像也未经验证。
3. 演示版、BLIP 对照和后续消融没有新增正式测试，且演示版未单独盲审。下一步应先用独立样本与人工交叉复评验证动作关系，再决定是否调整架构。

## 参考文献

1. Young, P., Lai, A., Hodosh, M., & Hockenmaier, J. *From Image Descriptions to Visual Denotations: New Similarity Metrics for Semantic Inference over Event Descriptions*. TACL, 2014. [ACL Anthology](https://aclanthology.org/Q14-1006/)
2. Karpathy, A., & Fei-Fei, L. *Deep Visual-Semantic Alignments for Generating Image Descriptions*. CVPR, 2015. [论文](https://arxiv.org/abs/1412.2306)
3. He, K., Zhang, X., Ren, S., & Sun, J. *Deep Residual Learning for Image Recognition*. CVPR, 2016. [论文](https://arxiv.org/abs/1512.03385)
4. Xu, K., et al. *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention*. ICML, 2015. [论文](https://arxiv.org/abs/1502.03044)
5. Radford, A., et al. *Learning Transferable Visual Models From Natural Language Supervision*. ICML, 2021. [论文](https://arxiv.org/abs/2103.00020)
6. Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. *Sigmoid Loss for Language Image Pre-Training*. ICCV, 2023. [论文](https://arxiv.org/abs/2303.15343)
7. Papineni, K., Roukos, S., Ward, T., & Zhu, W.-J. *BLEU: a Method for Automatic Evaluation of Machine Translation*. ACL, 2002. [ACL Anthology](https://aclanthology.org/P02-1040/)
8. Vedantam, R., Zitnick, C. L., & Parikh, D. *CIDEr: Consensus-based Image Description Evaluation*. CVPR, 2015. [论文](https://arxiv.org/abs/1411.5726)
9. Li, J., Li, D., Xiong, C., & Hoi, S. C. H. *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation*. ICML, 2022. [论文](https://arxiv.org/abs/2201.12086)

### 第三方实现、权重及 AI 协助披露

- ResNet50 使用 torchvision 的 ImageNet 预训练权重；CLIP RN50 使用 OpenCLIP 实现和 [timm/resnet50_clip.openai](https://huggingface.co/timm/resnet50_clip.openai) 权重，revision `ec3d92cf63a5f9d591f0d611b736895966c73076`。
- SigLIP 使用 `timm 1.0.19` 实现，权重为 [timm/vit_base_patch16_siglip_224.v2_webli](https://huggingface.co/timm/vit_base_patch16_siglip_224.v2_webli)，revision `4c3661e5ac879a276ddc5ddc6d3f0ecc78fd5d82`，文件 `model.safetensors`。BLIP 对照使用 [Salesforce/blip-image-captioning-large](https://huggingface.co/Salesforce/blip-image-captioning-large)，revision `353689b859fcf0523410b1806dace5fb46ecdf41`。计分使用第三方 `pycocoevalcap`。
- AI 助手参与代码编写与调试、实验自动化、匿名图片判读、文档初稿和结果整理；本文实图审核不是人工评审。提交前应按课程要求填写成员实际分工、复核结果及补充 AI 使用登记。本报告不把第三方预训练成果或 AI 判读记作人工原创工作。

### 附录：复现与实验产物

运行命令见 [项目 README](../README.md)，实验细节见 [前期实验总结](EXPERIMENT_SUMMARY.md) 和 [后续实验总结](FOLLOWUP_EXPERIMENTS.md)。以下路径相对项目根目录，均为本地记录，不随代码发布。

| 内容 | 本地记录 |
| --- | --- |
| 编码器短跑 | `outputs/siglip_b16_pilot_seed42_5k_5ep/summary.json` |
| `14×14` 全量验证与首轮 100 图审核 | `outputs/siglip_b16_grid14_full_seed42/summary.json`、同目录 `qualitative_val_n100_seed3407/audit_results.json` |
| 锁定协议与正式测试 | `outputs/siglip_grid14_followup/test_locked_protocol.json`、`test_summary.json` |
| BLIP 和 Gate 同图审核、严重错误分类 | `outputs/siglip_grid14_followup/blip_audit/`、`gate_audit/`、`failure_analysis/` |
| 部分解冻与冻结续训对照 | `outputs/siglip_grid14_followup/lastblock_prep/lastblock_summary.json` |
| 延长续训 | `outputs/siglip_grid14_frozen_extend20/summary.json` |
