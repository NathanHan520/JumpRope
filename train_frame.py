"""
训练帧级交叉分类器 — 自动寻找最优阈值
"""
import os, argparse, torch, json, numpy as np
from torch.utils.data import TensorDataset, DataLoader
from models.frame_classifier import FrameCrossClassifier, load_all_frames
from utils.dataset import SequenceDataset

CLASS_NAMES = ["OC", "OO", "CO", "CC"]


def find_best_thresholds(model, data_dir, device):
    """用验证集找最优聚合阈值, 只看模型概率均值, 不加惩罚"""
    best_acc, best_th = 0, 0.45
    va_path = os.path.join(data_dir, "val.pt")
    if os.path.exists(va_path):
        va_data = torch.load(va_path, weights_only=False)
    else:
        # 从 train.pt 划分 20% 做验证
        from sklearn.model_selection import train_test_split
        from utils.dataset import SequenceDataset
        train_ds = torch.load(os.path.join(data_dir, "train.pt"), weights_only=False)
        seqs, labs = zip(*list(train_ds))
        _, va_seqs, _, va_labs = train_test_split(seqs, labs, test_size=0.2, random_state=42, stratify=labs)
        va_data = SequenceDataset(va_seqs, va_labs)

    for th in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]:
        correct, total = 0, 0
        for seq, label in va_data:
            T = seq.shape[0]; s1, s2 = T // 3, 2 * T // 3
            feat = seq.numpy().astype(np.float32)[:, :63]
            mid_f = torch.from_numpy(feat[s1:s2]).float().to(device)
            back_f = torch.from_numpy(feat[s2:]).float().to(device)
            with torch.no_grad():
                m_prob = torch.sigmoid(model(mid_f)).mean().item()
                b_prob = torch.sigmoid(model(back_f)).mean().item()
            m_ok, b_ok = m_prob > th, b_prob > th
            if not m_ok and not b_ok: pred = 1
            elif m_ok and not b_ok:   pred = 2
            elif not m_ok and b_ok:   pred = 0
            else:                      pred = 3
            if pred == label.item(): correct += 1
            total += 1
        acc = correct / max(total, 1); print(f"    th={th:.2f} acc={acc:.1%}")
        if acc > best_acc: best_acc, best_th = acc, th

    print(f"\n  最优: agg_th={best_th} acc={best_acc:.1%}")
    return best_th, best_acc


def train(args):
    print("=" * 60)
    print("   帧级交叉分类器训练 + 自动阈值搜索")
    print("=" * 60)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda": print(f"[GPU] {torch.cuda.get_device_name(0)}")

    print("\n[1/3] 加载帧数据...")
    X_tr, y_tr, X_va, y_va = load_all_frames(args.data_dir)
    tr_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    tr_ld = DataLoader(tr_ds, batch_size=256, shuffle=True)
    pos = y_tr.sum(); neg = len(y_tr) - pos
    pos_weight = torch.tensor([neg / max(pos, 1)]).to(device)
    print(f"   正例(cross):{pos:.0f} 负例(open):{neg:.0f} 权重:{pos_weight.item():.2f}")

    print(f"\n[2/3] 训练 epochs={args.epochs} lr={args.lr}")
    model = FrameCrossClassifier().to(device)
    print(f"   参数: {sum(p.numel() for p in model.parameters()):,}")
    crit = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    best_loss, best_ep, best_state = float("inf"), 0, None
    for ep in range(1, args.epochs + 1):
        model.train(); tl, tt = 0.0, 0
        for x, y in tr_ld:
            x, y = x.to(device), y.to(device)
            # MixUp: 随机混合两个样本, 增强鲁棒性
            if torch.rand(1).item() < 0.3:
                perm = torch.randperm(len(x), device=device)
                lam = torch.rand(1, device=device) * 0.3 + 0.5  # 0.5~0.8
                x_mix = lam * x + (1 - lam) * x[perm]
                y_mix = lam * y + (1 - lam) * y[perm]
                opt.zero_grad(); loss = crit(model(x_mix), y_mix); loss.backward(); opt.step()
                tl += loss.item() * len(y); tt += len(y)
            opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step()
            tl += loss.item() * len(y); tt += len(y)
        sched.step()
        model.eval(); vl, vt, vc = 0.0, 0, 0
        with torch.no_grad():
            for x, y in DataLoader(TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va)), batch_size=256):
                x, y = x.to(device), y.to(device)
                preds = (torch.sigmoid(model(x)) > 0.5).float(); loss = crit(model(x), y)
                vl += loss.item() * len(y); vc += preds.eq(y).sum().item(); vt += len(y)
        if vl / vt < best_loss: best_loss, best_ep = vl / vt, ep; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep <= 5 or ep == args.epochs:
            print(f"  ep{ep:3d} tr={tl/tt:.4f} va={vl/vt:.4f} acc={vc/vt:.3f}")

    model.load_state_dict(best_state)
    print(f"\n[3/3] 搜索最优阈值...")
    a_th, acc = find_best_thresholds(model, args.data_dir, device)

    info = {"agg_threshold": a_th, "val_acc": acc, "feature_dim": 63}
    os.makedirs(args.save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.save_dir, "frame_cross.pt"))
    with open(os.path.join(args.save_dir, "frame_cross.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"\n[完成] {args.save_dir}/frame_cross.pt  best_loss={best_loss:.4f}")
    print(f"       聚合阈值={a_th} 验证准确率={acc:.1%}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="datasets/kp_dataset_v1")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--save_dir", default="weights")
    train(p.parse_args())
