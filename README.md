# 跳绳动作识别系统 v1

基于 YOLOv8-Pose + 跳频检测 + 帧级交叉分类器的跳绳双摇动作实时识别与计数。

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 命令行推理 (推荐)
python detect.py --source test.mp4 --save
python detect.py --source test.mp4 --threshold 0.45  # 手动调阈值
python detect.py                          # 摄像头
python detect.py --cam-id 1
python detect.py --source test.mp4 --use-gru          # 使用 GRU 模型
```

## 动作定义

| 代码 | 中文名 | 描述 |
|:----:|--------|------|
| OC | 过绳交叉 | 第一次过绳，第二次手臂交叉 |
| OO | 两次过绳 | 两次均过绳，手臂不交叉 |
| CO | 交叉过绳 | 第一次手臂交叉，第二次过绳 |
| CC | 两次交叉 | 两次手臂均交叉 |

## 分类原理

**三分法**：把一次跳跃的空中帧等分三段，忽略前段（受上一跳落地影响），判断中后两段的手臂交叉状态。

```
起跳 ──[前段 忽略]──[中段 第1次过绳]──[后段 第2次过绳]── 落地

中段直 后段直 → OO    中段叉 后段直 → CO
中段直 后段叉 → OC    中段叉 后段叉 → CC
```

两种模型实现：

- **帧级模型（主力）**：轻量 MLP（~11K 参数）逐帧判断手臂是否交叉，段内概率均值聚合后三分法分类。训练时用时间抖动 + MixUp 增强。
- **GRU 模型（备用）**：BiGRU + 注意力池化，直接对整段跳跃序列做 4 分类。参数量 ~600K，数据需求更高。

## 命令行参数

```bash
python detect.py --source <视频路径> [选项]

  --source      视频文件路径 (不传则用摄像头)
  --save        保存带标注的结果视频到 results/
  --cam-id      摄像头设备ID (默认 0)
  --threshold   交叉聚合阈值 (默认自动读取, CC太多调高, OO太多调低)
  --use-gru     使用 GRU 模型而非帧级模型
```

## 训练流程

### 数据集准备

视频文件按类别放在 `videos/` 的子目录中：

```
videos/
├── OC/   (过绳交叉, ~26个)
├── OO/   (两次过绳, ~25个)
├── CO/   (交叉过绳, ~25个)
└── CC/   (两次交叉, ~27个)
```

每个视频只包含一次跳跃动作。

```bash
# 构建数据集 (变长序列, 63维特征)
python utils/dataset.py --video_dir videos --output_dir datasets/kp_dataset_v1 --augment <N>
```

- `--augment 0`：无增强，用于帧级模型首次训练
- `--augment 10`：10 倍增强，用于 GRU 训练

### 帧级模型（主力）

```bash
# 1. 构建数据集 (建议先用无增强验证模型能正常学习)
python utils/dataset.py --video_dir videos --output_dir datasets/kp_dataset_v1 --augment 0

# 2. 训练 (自动搜索最优阈值)
python train_frame.py --data_dir datasets/kp_dataset_v1 --epochs 100

# 3. 推理
python detect.py --source test.mp4 --save
```

> **数据增强说明**：增强在 63 维特征空间上操作（噪声/镜像/时间扭曲等）。
> 先从 `--augment 0` 开始，验证模型正常后再尝试 `--augment 3~5` 逐步提升。
> 过高的增强倍数（如 10+）会导致特征信号被淹没，模型退化为常数输出（全判 CC）。

### GRU 序列模型（备用）

```bash
# 1. 构建数据集 (推荐10倍增强)
python utils/dataset.py --video_dir videos --output_dir datasets/kp_dataset_v1 --augment 10

# 2. 训练 (支持增强模式/LOVO交叉验证)
python train.py --data_dir datasets/kp_dataset_v1 --epochs 150 --batch_size 16

# 3. 推理
python detect.py --source test_videos\test001_100.mp4 
```

## 项目结构

```
├── detect.py              # CLI 推理入口
├── train_frame.py         # 帧级模型训练 + 自动阈值搜索
├── train.py               # GRU 序列模型训练 (支持LOVO)
├── fix_aug.py             # (已删除)
├── README.md
├── requirements.txt
│
├── models/
│   ├── frame_classifier.py # 帧级交叉分类器 (~11K参数, 二分类)
│   └── classifier.py       # GRU 序列模型 + 63维特征提取
│
├── utils/
│   ├── detector.py         # 跳频检测器 (髋部Y坐标四状态机)
│   └── dataset.py          # 数据集构建 + 7种数据增强
│
├── videos/                 # 训练视频 (按OC/OO/CO/CC分目录)
├── datasets/               # 预处理后的特征序列数据集
├── weights/                # 模型权重 + YOLOv8 姿态模型
│   ├── frame_cross.pt      # 帧级模型权重
│   ├── frame_cross.json    # 帧级模型配置 (含最优阈值)
│   ├── gru_best_v2.pt      # GRU 模型权重
│   ├── gru_best.pt         # GRU 旧版权重
│   └── yolov8s-pose.pt     # YOLOv8 姿态估计模型
├── results/                # 推理输出视频 + 历史记录
├── test_videos/            # 测试视频
└── __pycache__/            # Python 缓存
```

## 特征工程

每帧 63 维特征向量，肩部中心归一化：

| 特征组 | 维度 | 说明 |
|--------|:----:|------|
| 归一化坐标 | 34 | 17个关键点 × (x,y)，肩部中心归一化 |
| 置信度 | 17 | YOLO 关键点检测置信度 |
| 肘关节角度 | 4 | 左右肘角 (cos, sin) |
| 肩关节角度 | 4 | 左右肩角 (cos, sin) |
| 手腕间距比 | 1 | 双腕距 / 肩宽 |
| 手腕-肩心距 | 2 | 左右腕到肩部中心距离 |
| 臀-肩心距 | 1 | 臀部中心到肩部中心距离 |

## 数据增强

7 种增强方式，随机选择一种应用于每个样本：

| 增强 | 概率 | 说明 |
|------|:----:|------|
| 高斯噪声 | 30% | 对各特征组加自适应噪声 |
| 时间扭曲 | 15% | 锚点插值模拟不同跳跃速度 |
| 帧丢弃 | 15% | 随机丢帧后用临近帧插值填补 |
| 镜像 | 10% | 水平翻转 + 交换左右关键点 |
| 缩放 | 10% | 模拟不同拍摄距离 |
| 置信度降低 | 10% | 模拟 YOLO 漏检 |
| 随机裁剪 | 10% | 模拟视频截取位置不同 |

## 跳频检测

基于髋部 Y 坐标的四状态机：

```
地面 → 空中 → 最高点 → 落地(触发计数)
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| window | 60 | 滑动窗口帧数 |
| jump_std_factor | 0.5 | 离地阈值系数 |
| min_jump_frames | 2 | 最少空中帧数 |
| min_interval | 5 | 两跳最小间隔帧数 |

## 常见问题

**Q: CC 太多怎么办？**
A: 调高阈值 `python detect.py --source test.mp4 --threshold 0.50`

**Q: OO 太多（真交叉没识别）？**
A: 调低阈值 `python detect.py --source test.mp4 --threshold 0.30`

**Q: 只用 CC（模型退化为常数输出）？**
A: 数据增强倍数太高导致。重新用 `--augment 0` 重建数据集后重训帧级模型。

**Q: 跳跃计数不准？**
A: 确保光线充足、人体完整在画面中、距离 2-3 米。

**Q: 模型泛化差？**
A: 增加训练视频数量，确保角度、光线、人物多样化。

**Q: 帧级模型和 GRU 怎么选？**
A: 帧级模型速度快、数据需求低，适合大多数场景。GRU 准确率可能更高但需更多数据，通过 `--use-gru` 切换。

## 许可证

仅供学习研究使用。
