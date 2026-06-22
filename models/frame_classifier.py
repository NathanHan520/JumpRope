"""
帧级交叉分类器 — 判断单帧手臂是否交叉
极轻量: ~15K参数, 二分类, 不易过拟合
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np


class FrameCrossClassifier(nn.Module):
    """判断一帧手臂是否交叉 (二分类)"""
    def __init__(self, input_dim=63):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 96), nn.BatchNorm1d(96), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(96, 48), nn.BatchNorm1d(48), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(48, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)  # logits

    @torch.no_grad()
    def predict_proba(self, x):
        return torch.sigmoid(self(x))

    @torch.no_grad()
    def predict(self, x, threshold=0.5):
        return (self.predict_proba(x) > threshold).long()


def load_all_frames(dataset_dir="datasets/kp_dataset_v1"):
    """
    从训练集中提取所有帧 + 标签。
    标签: 1=交叉, 0=不交叉

    OC: 中段不叉(0) 后段叉(1)
    OO: 中段不叉(0) 后段不叉(0)
    CO: 中段叉(1)   后段不叉(0)
    CC: 中段叉(1)   后段叉(1)
    """
    import os
    from sklearn.model_selection import train_test_split
    from utils.dataset import SequenceDataset  # pickle 反序列化需要

    train_ds = torch.load(os.path.join(dataset_dir, "train.pt"), weights_only=False)
    val_path = os.path.join(dataset_dir, "val.pt")
    if os.path.exists(val_path):
        val_ds = torch.load(val_path, weights_only=False)
        datasets = [(train_ds, True), (val_ds, False)]
    else:
        # 没有 val.pt 时，从 train.pt 划分 20% 做验证
        seqs, labs = zip(*list(train_ds))
        seqs_train, seqs_val, labs_train, labs_val = train_test_split(
            seqs, labs, test_size=0.2, random_state=42, stratify=labs)
        train_ds = SequenceDataset(seqs_train, labs_train)
        val_ds = SequenceDataset(seqs_val, labs_val)
        datasets = [(train_ds, True), (val_ds, False)]

    X_train, y_train = [], []
    X_val, y_val = [], []

    for ds, is_train in datasets:
        X_list = X_train if is_train else X_val
        y_list = y_train if is_train else y_val
        for seq, label in ds:
            T = seq.shape[0]; cls_id = label.item()

            if is_train:
                # 训练集: 随机抖动三分边界 ±15%, 模拟真实验证时的对齐误差
                jitter = np.random.uniform(-0.15, 0.15) * T
                s1 = max(2, int(T // 3 + jitter))
                s2 = max(s1 + 2, int(2 * T // 3 + jitter))
            else:
                s1, s2 = T // 3, 2 * T // 3

            mid_label = 0 if cls_id in (0, 1) else 1
            back_label = 1 if cls_id in (0, 3) else 0

            for t in range(s1, s2):
                X_list.append(seq[t].numpy())
                y_list.append(mid_label)
            for t in range(s2, T):
                X_list.append(seq[t].numpy())
                y_list.append(back_label)

    X_train = np.stack(X_train).astype(np.float32)
    y_train = np.array(y_train, dtype=np.float32)
    X_val = np.stack(X_val).astype(np.float32)
    y_val = np.array(y_val, dtype=np.float32)

    print(f"[数据] train:{len(X_train)} 正例:{int(y_train.sum())} 负例:{len(y_train)-int(y_train.sum())}")
    print(f"       val:  {len(X_val)} 正例:{int(y_val.sum())} 负例:{len(y_val)-int(y_val.sum())}")
    return X_train, y_train, X_val, y_val
