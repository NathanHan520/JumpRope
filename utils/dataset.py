"""
数据集构建 v2 — 变长序列 + 特征级/时序级增强 + LOVO划分
存储: (63维序列, 标签)
"""
import os, sys, cv2, torch, numpy as np
from pathlib import Path; from glob import glob
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ultralytics import YOLO
from utils.detector import JumpDetector
from models.classifier import extract_features, FEATURE_DIM

POSE_MODEL = "weights/yolov8s-pose.pt"
CLASS_MAP = {"OC": 0, "OO": 1, "CO": 2, "CC": 3}
CLASS_NAMES = ["OC", "OO", "CO", "CC"]


class SequenceDataset(torch.utils.data.Dataset):
    def __init__(self, X, y):
        self.X = [torch.from_numpy(x).float() if isinstance(x, np.ndarray) else x.float() for x in X]
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]


# ==================== 特征级增强 ====================

# 特征分组索引
_NORM_XY = slice(0, 34)       # 17*2 归一化坐标
_CONF    = slice(34, 51)      # 17 置信度
_ANGLE   = slice(51, 59)      # 4个关节角*cos,sin -> 8
_GEO     = slice(59, 63)      # 4 几何特征

def _group_std(seq):
    """各特征组的标准差，用于自适应噪声强度"""
    stds = np.zeros(4)
    stds[0] = np.std(seq[:, _NORM_XY]) or 1e-6
    stds[1] = np.std(seq[:, _CONF]) or 1e-6
    stds[2] = np.std(seq[:, _ANGLE]) or 1e-6
    stds[3] = np.std(seq[:, _GEO]) or 1e-6
    return stds

def aug_noise(seq, strength=0.03):
    """对各组加不同强度的噪声"""
    s = _group_std(seq)
    out = seq.copy()
    out[:, _NORM_XY] += np.random.normal(0, s[0]*strength, (_NORM_XY.stop-_NORM_XY.start,))
    out[:, _CONF]     += np.random.normal(0, s[1]*strength*0.1, (_CONF.stop-_CONF.start,))
    out[:, _ANGLE]    += np.random.normal(0, s[2]*strength*0.1, (_ANGLE.stop-_ANGLE.start,))
    out[:, _GEO]      += np.random.normal(0, s[3]*strength*0.1, (_GEO.stop-_GEO.start,))
    return out.astype(np.float32)

def aug_mirror(seq):
    """水平镜像：仅对归一化坐标的X轴取反"""
    out = seq.copy()
    T = out.shape[0]
    # X坐标取反 (每隔一个)
    out[:, _NORM_XY][:, ::2] = -out[:, _NORM_XY][:, ::2]
    # 交换左右关键点: 0鼻,1左眼,2右眼,3左耳,4右耳,5左肩,6右肩,7左肘,8右肘,9左手腕,10右手腕,11左髋,12右髋,13左膝,14右膝,15左脚踝,16右脚踝
    swap_pairs = [(1,2),(3,4),(5,6),(7,8),(9,10),(11,12),(13,14),(15,16)]
    xy_block = out[:, _NORM_XY].reshape(T, 17, 2)
    for l, r in swap_pairs:
        xy_block[:, [l, r]] = xy_block[:, [r, l]]
    out[:, _NORM_XY] = xy_block.reshape(T, 34)
    # 角度特征镜像后sign翻转 (cos不变, sin取反)
    out[:, _ANGLE][:, 1::2] = -out[:, _ANGLE][:, 1::2]
    return out.astype(np.float32)

def aug_scale(seq, factor_range=(0.85, 1.15)):
    """缩放增强：模拟不同拍摄距离"""
    out = seq.copy()
    f = np.random.uniform(*factor_range)
    out[:, _NORM_XY] *= f
    out[:, _GEO] *= f
    return out.astype(np.float32)

def aug_conf_drop(seq, drop_prob=0.15):
    """随机降低某些关键点置信度，模拟YOLO漏检"""
    out = seq.copy()
    conf = out[:, _CONF].copy()
    mask = np.random.rand(17) < drop_prob
    conf[:, mask] *= np.random.uniform(0.1, 0.5, mask.sum())
    out[:, _CONF] = conf
    # 低置信度的坐标清零
    for i in range(17):
        if mask[i]:
            out[:, _NORM_XY][:, i*2:i*2+2] = 0.0
    return out.astype(np.float32)


# ==================== 时序级增强 ====================

def aug_time_warp(seq, factor=0.2):
    """时间扭曲：模拟不同跳跃速度"""
    T, D = seq.shape
    n_anchors = min(5, T)
    anchor = np.linspace(0, T-1, n_anchors).astype(int)
    jitter = np.random.uniform(-factor*T, factor*T, n_anchors)
    warped = np.sort(np.clip(anchor + jitter, 0, T-1))
    # 去重，避免 np.interp 报错
    unique_idx = np.unique(warped, return_index=True)[1]
    warped = warped[unique_idx]
    anchor = anchor[unique_idx]
    out = np.zeros_like(seq)
    for d in range(D):
        out[:, d] = np.interp(np.arange(T), warped, seq[anchor, d])
    return out.astype(np.float32)

def aug_frame_dropout(seq, drop_prob=0.08):
    """随机丢弃帧，用前后帧插值填补"""
    T, D = seq.shape
    out = seq.copy()
    drop_mask = np.random.rand(T) < drop_prob
    if drop_mask.sum() == 0:
        return out
    for d in range(D):
        vals = out[:, d]
        for i in np.where(drop_mask)[0]:
            left = max(0, i-1)
            right = min(T-1, i+1)
            if left == i: out[i, d] = vals[right]
            elif right == i: out[i, d] = vals[left]
            else: out[i, d] = (vals[left] + vals[right]) / 2
    return out.astype(np.float32)

def aug_random_crop(seq, min_ratio=0.6, max_ratio=0.95):
    """随机裁剪序列，模拟视频截取位置不同"""
    T = seq.shape[0]
    crop_len = int(T * np.random.uniform(min_ratio, max_ratio))
    if crop_len < 4: crop_len = 4
    start = np.random.randint(0, T - crop_len + 1)
    return seq[start:start+crop_len].copy()


# ==================== 组合增强 ====================

def augment(seq):
    """随机选择一种增强方式"""
    t = np.random.choice([
        "noise", "noise",           # 30% 噪声
        "mirror",                    # 10% 镜像
        "scale",                     # 10% 缩放
        "conf_drop",                 # 10% 置信度下降
        "time_warp",                 # 15% 时间扭曲
        "frame_dropout",             # 15% 帧丢弃
        "crop",                      # 10% 随机裁剪
    ])
    if t == "noise": return aug_noise(seq)
    if t == "mirror": return aug_mirror(seq)
    if t == "scale": return aug_scale(seq)
    if t == "conf_drop": return aug_conf_drop(seq)
    if t == "time_warp": return aug_time_warp(seq)
    if t == "frame_dropout": return aug_frame_dropout(seq)
    if t == "crop": return aug_random_crop(seq)
    return seq


# ==================== 提取 ====================

def extract_sequences(video_path, pose_model):
    """从视频中提取所有跳跃的63维特征序列"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 5:
        cap.release()
        return []

    all_kps = []
    detector = JumpDetector()

    for _ in range(total):
        ret, frame = cap.read()
        if not ret:
            break
        results = pose_model(frame, verbose=False)
        kps = None
        if len(results) > 0 and results[0].keypoints is not None and len(results[0].keypoints) > 0:
            r = results[0]
            kd = r.keypoints.data
            idx = 0
            if r.boxes is not None and len(r.boxes) > 0:
                idx = int(((r.boxes.xyxy[:, 2] - r.boxes.xyxy[:, 0]) *
                           (r.boxes.xyxy[:, 3] - r.boxes.xyxy[:, 1])).argmax())
            kps = kd[idx].cpu().numpy().astype(np.float32)
        all_kps.append(kps if kps is not None else np.zeros((17, 3), dtype=np.float32))
        detector.update(len(all_kps) - 1, all_kps[-1])
    cap.release()

    # 收集跳跃峰值
    peaks = list(detector.jump_peaks)
    if not peaks:
        # 回退：找最低点作为跳跃
        hip = [(i, (k[11, 1] + k[12, 1]) / 2.0) for i, k in enumerate(all_kps)
               if k[11, 2] > 0.2 and k[12, 2] > 0.2]
        if len(hip) < 3:
            return []
        peaks = [min(hip, key=lambda x: x[1])[0]]

    seqs = []
    for p in peaks:
        buf = all_kps[max(0, p - 30):min(len(all_kps), p + 30)]
        if len(buf) < 4:
            continue
        # 找到起跳点（髋部开始上升的位置）
        start = 0
        for i in range(min(5, len(buf) - 1)):
            if buf[i][11, 2] > 0.2 and buf[i][12, 2] > 0.2:
                if i > 0 and (buf[i][11, 1] + buf[i][12, 1]) / 2 < \
                        (buf[i - 1][11, 1] + buf[i - 1][12, 1]) / 2 - 2:
                    start = i
                    break
        kp_seq = np.stack(buf[start:])
        if kp_seq.shape[0] < 4:
            continue

        # 提取63维特征
        T = kp_seq.shape[0]
        feat = np.zeros((T, FEATURE_DIM), dtype=np.float32)
        for t in range(T):
            if np.sum(kp_seq[t, :, 2]) > 0:
                feat[t] = extract_features(kp_seq[t])
        seqs.append(feat)

    return seqs


# ==================== 数据集构建 ====================

def build_dataset(video_dir="videos", output_dir="datasets/kp_dataset_v1", augment_ratio=5):
    """
    构建训练数据集
    
    Args:
        video_dir: 视频目录
        output_dir: 输出目录
        augment_ratio: 每个原始样本的增强倍数（0表示不增强）
    """
    print("=" * 60)
    print("   构建训练数据集 v2 (纯时序 + 特征/时序增强)")
    print("=" * 60)

    pose = YOLO(POSE_MODEL)
    video_files = []
    for cls_name in sorted(CLASS_MAP.keys()):
        d = os.path.join(video_dir, cls_name)
        if not os.path.isdir(d):
            continue
        found = []
        for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv", "*.MP4"):
            found.extend(glob(os.path.join(d, ext)))
        for f in found:
            video_files.append((f, CLASS_MAP[cls_name], cls_name))
        print(f"  {cls_name}: {len(found)} videos")

    if not video_files:
        print("No videos found!")
        return

    X_raw, y_raw, video_names = [], [], []
    ok, fail = 0, 0
    nv = len(video_files)

    for vi, (vp, cid, cname) in enumerate(video_files):
        print(f"  [{vi+1}/{nv}] {Path(vp).name} ...", end=" ")
        seqs = extract_sequences(vp, pose)
        if not seqs:
            print("FAIL")
            fail += 1
            continue
        ok += 1
        print(f"{len(seqs)} jumps")
        for seq in seqs:
            X_raw.append(seq)
            y_raw.append(cid)
            video_names.append(cname)

    n_raw = len(X_raw)
    print(f"\n  原始提取: {ok}/{nv} 视频, {n_raw} 个跳跃序列")
    for cid in sorted(Counter(y_raw)):
        print(f"    {CLASS_NAMES[cid]}: {Counter(y_raw)[cid]}")

    if n_raw == 0:
        print("No sequences extracted. Exiting.")
        return

    # 增强
    if augment_ratio > 0:
        print(f"\n  数据增强 (x{augment_ratio})...")
        X_aug, y_aug, vn_aug = [], [], []
        for seq, label, vn in zip(X_raw, y_raw, video_names):
            X_aug.append(seq); y_aug.append(label); vn_aug.append(vn)  # 原始
            for _ in range(augment_ratio):
                X_aug.append(augment(seq)); y_aug.append(label); vn_aug.append(vn)
        X_raw, y_raw, video_names = X_aug, y_aug, vn_aug
        print(f"  增强后: {len(X_raw)} 序列")
        for cid in sorted(Counter(y_aug)):
            print(f"    {CLASS_NAMES[cid]}: {Counter(y_aug)[cid]}")

    # ===== LOVO (Leave-One-Video-Out) 划分 =====
    # 按视频分组
    video_groups = {}
    for i, vn in enumerate(video_names):
        if vn not in video_groups:
            video_groups[vn] = {"indices": [], "labels": []}
        video_groups[vn]["indices"].append(i)
        video_groups[vn]["labels"].append(y_raw[i])

    # 如果没有增强，用LOVO；如果有增强，用分层随机划分
    if augment_ratio == 0:
        # LOVO: 每次留一个视频做测试
        fold_indices = []
        for vn, group in video_groups.items():
            fold_indices.append(group["indices"])
        
        # 保存LOVO信息
        os.makedirs(output_dir, exist_ok=True)
        import json
        lovo_info = {
            "fold_video_names": list(video_groups.keys()),
            "fold_indices": [[int(x) for x in fi] for fi in fold_indices]
        }
        with open(os.path.join(output_dir, "lovo_folds.json"), "w") as f:
            json.dump(lovo_info, f, indent=2)
        
        # 仍保存一个train.pt用于单折训练
        all_X = [X_raw[i] for i in range(len(X_raw))]
        all_y = y_raw
        ds = SequenceDataset(all_X, all_y)
        torch.save(ds, os.path.join(output_dir, "train.pt"))
        
        lens = [x.shape[0] for x in all_X]
        with open(os.path.join(output_dir, "info.txt"), "w") as f:
            f.write(f"FEATURE_DIM={FEATURE_DIM} CLASSES={CLASS_NAMES}\n")
            f.write(f"SAMPLES={len(all_X)} AUGMENT_RATIO=0\n")
            f.write(f"MIN_LEN={min(lens)} MAX_LEN={max(lens)} AVG_LEN={np.mean(lens):.1f}\n")
            f.write(f"VIDEO_GROUPS={len(video_groups)}\n")
            f.write(f"USE_LOVO=True\n")
        print(f"\n  LOVO划分已保存: {len(fold_indices)} 折, 每折留1个视频测试")
        print(f"  数据保存至 {output_dir}/")
        return

    # 增强模式：按视频分层划分
    # 先按视频分组，再从每组中划分
    X_train, X_val, X_test = [], [], []
    y_train, y_val, y_test = [], [], []

    for vn, group in video_groups.items():
        indices = group["indices"]
        labels = group["labels"]
        
        # 该视频的所有样本
        X_vid = [X_raw[i] for i in indices]
        y_vid = np.array(labels)
        
        # 按标签分层划分 80/10/10
        for cid in range(4):
            cid_indices = [i for i in range(len(indices)) if y_vid[i] == cid]
            if len(cid_indices) <= 2:
                # 样本太少，全部给训练集
                X_train.extend([X_vid[i] for i in cid_indices])
                y_train.extend([y_vid[i] for i in cid_indices])
                continue
            
            # 按比例划分
            n_total = len(cid_indices)
            n_test = max(1, n_total // 10)
            n_val = max(1, n_total // 10)
            n_tr = n_total - n_test - n_val
            
            X_vid_cid = [X_vid[i] for i in cid_indices]
            y_vid_cid = [y_vid[i] for i in cid_indices]
            
            if n_tr > 0:
                X_train.extend(X_vid_cid[:n_tr])
                y_train.extend(y_vid_cid[:n_tr])
            if n_val > 0:
                X_val.extend(X_vid_cid[n_tr:n_tr+n_val])
                y_val.extend(y_vid_cid[n_tr:n_tr+n_val])
            if n_test > 0:
                X_test.extend(X_vid_cid[n_tr+n_val:])
                y_test.extend(y_vid_cid[n_tr+n_val:])

    # 保存
    os.makedirs(output_dir, exist_ok=True)
    for name, xx, yy in [("train", X_train, y_train),
                          ("val", X_val, y_val),
                          ("test", X_test, y_test)]:
        ds = SequenceDataset(list(xx), yy)
        torch.save(ds, os.path.join(output_dir, f"{name}.pt"))

    lens = [x.shape[0] for x in X_train]
    with open(os.path.join(output_dir, "info.txt"), "w") as f:
        f.write(f"FEATURE_DIM={FEATURE_DIM} CLASSES={CLASS_NAMES}\n")
        f.write(f"TRAIN={len(X_train)} VAL={len(X_val)} TEST={len(X_test)}\n")
        f.write(f"AUGMENT_RATIO={augment_ratio}\n")
        f.write(f"MIN_LEN={min(lens)} MAX_LEN={max(lens)} AVG_LEN={np.mean(lens):.1f}\n")
        f.write(f"VIDEO_GROUPS={len(video_groups)}\n")
        f.write(f"USE_LOVO=False\n")

    print(f"\n  划分: train={len(X_train)} val={len(X_val)} test={len(X_test)}")
    print(f"  数据保存至 {output_dir}/")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--video_dir", default="videos")
    p.add_argument("--output_dir", default="datasets/kp_dataset_v1")
    p.add_argument("--augment", type=int, default=5, help="增强倍数 (0=不增强,用LOVO)")
    a = p.parse_args()
    build_dataset(a.video_dir, a.output_dir, a.augment)
