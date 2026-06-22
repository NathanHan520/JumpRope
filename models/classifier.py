"""
GRU分类器 v2 — 纯时序建模，移除rope全局特征
序列: (B, T, 63)  输出: (B, 4类)
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np

NOSE = 0; L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8; L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12

FEATURE_DIM = 63


def _angle_cos_sin(a, b, c):
    ba, bc = a - b, c - b
    cos_v = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    cos_v = np.clip(cos_v, -1.0, 1.0)
    sin_v = np.sqrt(max(0, 1.0 - cos_v ** 2)) * np.sign(np.cross(ba, bc))
    return cos_v, sin_v


def extract_features(kps, conf_thresh=0.2):
    """单帧63维特征"""
    kps = kps.copy().astype(np.float32)
    xy, conf = kps[:, :2], kps[:, 2]
    
    if conf[L_SHOULDER] > conf_thresh and conf[R_SHOULDER] > conf_thresh:
        cx = (xy[L_SHOULDER, 0] + xy[R_SHOULDER, 0]) / 2.0
        cy = (xy[L_SHOULDER, 1] + xy[R_SHOULDER, 1]) / 2.0
        scale = float(np.linalg.norm(xy[L_SHOULDER] - xy[R_SHOULDER]))
    elif conf[L_HIP] > conf_thresh and conf[R_HIP] > conf_thresh:
        cx = (xy[L_HIP, 0] + xy[R_HIP, 0]) / 2.0
        cy = (xy[L_HIP, 1] + xy[R_HIP, 1]) / 2.0
        scale = float(np.linalg.norm(xy[L_HIP] - xy[R_HIP]))
    else:
        cx, cy, scale = 0.5, 0.5, 1.0
    
    if scale < 1e-6:
        scale = 1.0
    
    norm_xy = (xy - [cx, cy]) / scale
    for i in range(17):
        if conf[i] < conf_thresh:
            norm_xy[i] = 0.0
    
    geo = []
    # 左肘角
    if conf[L_SHOULDER] > conf_thresh and conf[L_ELBOW] > conf_thresh and conf[L_WRIST] > conf_thresh:
        geo.extend(_angle_cos_sin(norm_xy[L_SHOULDER], norm_xy[L_ELBOW], norm_xy[L_WRIST]))
    else:
        geo.extend([0.0, 0.0])
    # 右肘角
    if conf[R_SHOULDER] > conf_thresh and conf[R_ELBOW] > conf_thresh and conf[R_WRIST] > conf_thresh:
        geo.extend(_angle_cos_sin(norm_xy[R_SHOULDER], norm_xy[R_ELBOW], norm_xy[R_WRIST]))
    else:
        geo.extend([0.0, 0.0])
    # 左肩角
    if conf[L_ELBOW] > conf_thresh and conf[L_SHOULDER] > conf_thresh and conf[L_HIP] > conf_thresh:
        geo.extend(_angle_cos_sin(norm_xy[L_ELBOW], norm_xy[L_SHOULDER], norm_xy[L_HIP]))
    else:
        geo.extend([0.0, 0.0])
    # 右肩角
    if conf[R_ELBOW] > conf_thresh and conf[R_SHOULDER] > conf_thresh and conf[R_HIP] > conf_thresh:
        geo.extend(_angle_cos_sin(norm_xy[R_ELBOW], norm_xy[R_SHOULDER], norm_xy[R_HIP]))
    else:
        geo.extend([0.0, 0.0])
    # 手腕间距比
    if conf[L_WRIST] > conf_thresh and conf[R_WRIST] > conf_thresh:
        geo.append(float(np.linalg.norm(norm_xy[L_WRIST] - norm_xy[R_WRIST])))
    else:
        geo.append(1.0)
    # 手腕-肩心距
    sc = np.array([(norm_xy[L_SHOULDER, 0] + norm_xy[R_SHOULDER, 0]) / 2,
                   (norm_xy[L_SHOULDER, 1] + norm_xy[R_SHOULDER, 1]) / 2])
    geo.append(float(np.linalg.norm(norm_xy[L_WRIST] - sc)) if conf[L_WRIST] > conf_thresh else 1.0)
    geo.append(float(np.linalg.norm(norm_xy[R_WRIST] - sc)) if conf[R_WRIST] > conf_thresh else 1.0)
    # 臀-肩心距
    if conf[L_HIP] > conf_thresh and conf[R_HIP] > conf_thresh:
        hc = np.array([(norm_xy[L_HIP, 0] + norm_xy[R_HIP, 0]) / 2,
                       (norm_xy[L_HIP, 1] + norm_xy[R_HIP, 1]) / 2])
        geo.append(float(np.linalg.norm(hc - sc)))
    else:
        geo.append(1.0)
    
    return np.concatenate([norm_xy.flatten(), conf, np.array(geo, dtype=np.float32)]).astype(np.float32)


def collate_fn(batch):
    """变长序列批量打包: (seqs, labels)"""
    seqs, labels = zip(*batch)
    lengths = torch.tensor([s.shape[0] for s in seqs])
    max_len = max(lengths)
    padded = torch.zeros(len(seqs), max_len, seqs[0].shape[-1])
    for i, s in enumerate(seqs):
        padded[i, :s.shape[0]] = s
    return padded, lengths, torch.tensor(labels)


class AttentionPool(nn.Module):
    """可解释的注意力池化"""
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, x, lengths):
        """
        Args:
            x: (B, T, D)
            lengths: (B,) 有效长度
        Returns:
            (B, D) 上下文向量
        """
        # 计算注意力分数
        scores = self.attn_net(x).squeeze(-1)  # (B, T)
        # 掩码无效帧
        mask = torch.arange(x.size(1), device=x.device).unsqueeze(0) >= lengths.unsqueeze(1)
        scores = scores.masked_fill(mask, float("-inf"))
        # Softmax
        attn = F.softmax(scores, dim=1)
        # 加权求和
        context = torch.bmm(attn.unsqueeze(1), x).squeeze(1)  # (B, D)
        return context


class GRUClassifier(nn.Module):
    """
    纯时序GRU分类器 v2
    - BiGRU + 注意力池化
    - 多层MLP分类头
    - 不再依赖rope特征
    """
    def __init__(self, input_dim=FEATURE_DIM, hidden_dim=256, num_layers=3,
                 num_classes=4, dropout=0.3):
        super().__init__()
        
        # BiGRU
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        gru_out = hidden_dim * 2  # bidirectional
        
        # LayerNorm (在pack之前做，避免填充影响)
        self.layer_norm = nn.LayerNorm(gru_out)
        
        # 注意力池化
        self.attention = AttentionPool(gru_out)
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(gru_out, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, num_classes),
        )
    
    def forward(self, x, lengths=None):
        """
        Args:
            x: (B, T, D) 输入序列
            lengths: (B,) 每个序列的有效长度（可选）
        Returns:
            (B, num_classes)  logits
        """
        if lengths is not None:
            # 使用pack_padded_sequence提高效率
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            gru_out, _ = self.gru(packed)
            gru_out, _ = nn.utils.rnn.pad_packed_sequence(gru_out, batch_first=True)
        else:
            gru_out, _ = self.gru(x)
        
        # LayerNorm
        gru_out = self.layer_norm(gru_out)
        
        # 注意力池化
        if lengths is not None:
            ctx = self.attention(gru_out, lengths)
        else:
            # 没有lengths信息时，用均值池化
            ctx = gru_out.mean(dim=1)
        
        # 分类
        return self.classifier(ctx)


# 兼容旧接口的wrapper
class GRUClassifierOld(nn.Module):
    """兼容旧版detect.py的调用方式 (x, ln, rope)"""
    def __init__(self, input_dim=FEATURE_DIM, hidden_dim=256, num_layers=3,
                 num_classes=4, dropout=0.3):
        super().__init__()
        self.model = GRUClassifier(input_dim, hidden_dim, num_layers, num_classes, dropout)
    
    def forward(self, x, lengths=None, rope=None):
        # 忽略rope参数
        return self.model(x, lengths)
