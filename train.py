"""
GRU分类器训练 v2.1 — 灵活训练模式
支持: 增强模式(随机划分) / LOVO模式(按视频划分)
"""
import os, argparse, json, copy
import torch, torch.nn as nn, numpy as np
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from sklearn.metrics import confusion_matrix, classification_report

from models.classifier import GRUClassifier, collate_fn, FEATURE_DIM
from utils.dataset import SequenceDataset, CLASS_NAMES


def load_dataset(data_dir, split="train"):
    """加载数据集"""
    path = os.path.join(data_dir, f"{split}.pt")
    if not os.path.exists(path):
        return None
    ds = torch.load(path, weights_only=False)
    return ds


def get_class_weights(dataset, device="cpu"):
    """计算类别权重"""
    counts = torch.zeros(4, device=device)
    for _, y in dataset:
        for c in range(4):
            counts[c] += (y == c).sum()
    total = counts.sum()
    weights = total / (4 * (counts + 1e-6))
    return weights / weights.mean()


class AdaptiveFocalLoss(nn.Module):
    """
    自适应难例加权 + 标签平滑
    比标准Focal Loss更稳定，避免极端难例主导训练
    """
    def __init__(self, num_classes=4, smoothing=0.1, gamma=1.5):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.gamma = gamma
    
    def forward(self, logits, targets):
        # 交叉熵
        ce = nn.functional.cross_entropy(logits, targets, reduction='none')
        
        # 标签平滑
        n = logits.size(0)
        soft_targets = torch.full((n, self.num_classes), self.smoothing / (self.num_classes - 1), device=logits.device)
        soft_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        
        # 平滑后的loss
        ce_smooth = -(soft_targets * torch.log_softmax(logits, -1)).sum(-1)
        
        # 难例加权
        pt = torch.softmax(logits, -1).gather(1, targets.unsqueeze(1)).squeeze(1)
        weights = (1 - pt) ** self.gamma
        
        return (ce_smooth * weights).mean()


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp=True):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    
    for seq, lengths, label in loader:
        seq, label = seq.to(device), label.to(device)
        lengths = lengths.to(device)
        
        optimizer.zero_grad()
        
        if use_amp and device == "cuda":
            with autocast("cuda"):
                output = model(seq, lengths)
                loss = criterion(output, label)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            output = model(seq, lengths)
            loss = criterion(output, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        
        total_loss += loss.item() * label.size(0)
        correct += output.argmax(1).eq(label).sum().item()
        total += label.size(0)
    
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    
    for seq, lengths, label in loader:
        seq, label = seq.to(device), label.to(device)
        lengths = lengths.to(device)
        
        output = model(seq, lengths)
        loss = criterion(output, label)
        
        total_loss += loss.item() * label.size(0)
        preds = output.argmax(1)
        correct += preds.eq(label).sum().item()
        total += label.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(label.cpu().tolist())
    
    return total_loss / total, correct / total, all_preds, all_labels


def lr_cosine_warmup(epoch, warmup, total_epochs):
    """余弦退火 + warmup 学习率调度"""
    if epoch < warmup:
        return (epoch + 1) / warmup
    progress = (epoch - warmup) / max(1, total_epochs - warmup)
    return 0.5 * (1 + np.cos(np.pi * progress))


def build_loader(dataset, batch_size=32, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, 
                      collate_fn=collate_fn, drop_last=False)


def run_training(args):
    print("=" * 60)
    print("   GRU Classifier Training v2.1")
    print(f"   模式: {'增强+随机划分' if args.augment > 0 else 'LOVO交叉验证'}")
    print(f"   hidden={args.hidden_dim}, layers={args.num_layers}, dropout={args.dropout}")
    print("=" * 60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        print(f"[GPU] {torch.cuda.get_device_name(0)}")
    
    data_dir = args.data_dir
    
    # ========== LOVO 模式 ==========
    if args.augment == 0:
        return run_lovo_training(args, device, data_dir)
    
    # ========== 增强模式 ==========
    print(f"\n[数据] 加载增强数据集 (augment={args.augment})...")
    
    train_ds = load_dataset(data_dir, "train")
    val_ds = load_dataset(data_dir, "val")
    test_ds = load_dataset(data_dir, "test")
    
    if train_ds is None:
        print("[错误] 未找到训练数据，请先运行: python utils/dataset.py --augment 5")
        return
    
    print(f"[数据] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
    
    train_loader = build_loader(train_ds, args.batch_size, shuffle=True)
    val_loader = build_loader(val_ds, args.batch_size, shuffle=False)
    test_loader = build_loader(test_ds, args.batch_size, shuffle=False)
    
    # 类别权重
    cw = get_class_weights(train_ds, device)
    print(f"[权重] {[f'{w:.2f}' for w in cw.cpu().tolist()]}")
    
    # 模型
    model = GRUClassifier(
        input_dim=FEATURE_DIM,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_classes=4,
        dropout=args.dropout
    ).to(device)
    
    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[模型] 参数量: {param_count:.2f}M")
    
    # 损失 & 优化器
    criterion = AdaptiveFocalLoss(num_classes=4, smoothing=args.smoothing, gamma=args.focal_gamma)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, 
                                                  lambda ep: lr_cosine_warmup(ep, args.warmup, args.epochs))
    
    scaler = GradScaler("cuda") if device == "cuda" else None
    
    # 训练循环
    best_acc = 0.0
    best_state = None
    patience_counter = 0
    
    print(f"\n{'Ep':>4} | {'TrLoss':>8} | {'TrAcc':>6} | {'VaLoss':>8} | {'VaAcc':>6} | {'LR':>10} | {'Note'}")
    print("-" * 70)
    
    for ep in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        
        scheduler.step()
        lr = scheduler.get_last_lr()[0]
        
        note = ""
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
            note = "best"
        else:
            patience_counter += 1
        
        if patience_counter >= args.patience:
            note = f"patience({args.patience})"
        
        if ep % 5 == 0 or ep == 1 or note:
            print(f"{ep:>4} | {tr_loss:>8.4f} | {tr_acc:>6.2%} | {val_loss:>8.4f} | {val_acc:>6.2%} | {lr:>.2e} | {note}")
    
    # 加载最佳模型
    model.load_state_dict(best_state)
    print(f"\n[最佳验证准确率] {best_acc:.4f} ({best_acc*100:.1f}%)")
    
    # 测试集评估
    print("\n[测试集评估]")
    test_loss, test_acc, preds, labels = evaluate(model, test_loader, criterion, device)
    print(f"  Test Acc: {test_acc:.4f} ({test_acc*100:.1f}%)")
    
    # 混淆矩阵
    cm = confusion_matrix(labels, preds, labels=list(range(4)))
    print(f"\n  混淆矩阵:")
    print(f"        {''.join(f'{n:>5s}' for n in CLASS_NAMES)}")
    for i, n in enumerate(CLASS_NAMES):
        print(f"  {n:2s}  {''.join(f'{v:5d}' for v in cm[i])}")
    
    print(f"\n  逐类准确率:")
    for i, n in enumerate(CLASS_NAMES):
        total_i = cm[i].sum()
        if total_i > 0:
            acc = cm[i, i] / total_i * 100
        else:
            acc = 0
        print(f"    {n}: {cm[i,i]:3d}/{total_i:3d} = {acc:.1f}%")
    
    # 保存
    os.makedirs(args.save_dir, exist_ok=True)
    save_path = os.path.join(args.save_dir, "gru_best_v2.pt")
    torch.save(model.state_dict(), save_path)
    print(f"\n[完成] 模型保存至 {save_path}  acc={test_acc:.4f}")
    
    # 保存训练配置
    config = {
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "lr": args.lr,
        "focal_gamma": args.focal_gamma,
        "epochs": args.epochs,
        "best_val_acc": best_acc,
        "test_acc": test_acc
    }
    with open(os.path.join(args.save_dir, "train_config_v2.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(f"[配置] 已保存至 {args.save_dir}/train_config_v2.json")


def run_lovo_training(args, device, data_dir):
    """LOVO 交叉验证训练"""
    print(f"\n[模式] LOVO 交叉验证")
    
    # 加载LOVO配置
    lovo_path = os.path.join(data_dir, "lovo_folds.json")
    if not os.path.exists(lovo_path):
        print("[错误] 未找到LOVO配置，请先运行: python utils/dataset.py --augment 0")
        return
    
    with open(lovo_path) as f:
        lovo_info = json.load(f)
    
    folds = lovo_info["fold_indices"]
    fold_names = lovo_info["fold_video_names"]
    
    # 加载完整数据集
    full_ds = load_dataset(data_dir, "train")
    if full_ds is None:
        print("[错误] 未找到完整数据集")
        return
    
    print(f"[数据] 共 {len(fold_names)} 个视频, {len(full_ds)} 个序列")
    
    all_test_accs = []
    all_test_preds = []
    all_test_labels = []
    
    for fold_i, test_indices in enumerate(folds):
        print(f"\n--- Fold {fold_i+1}/{len(folds)} ---")
        print(f"  测试视频: {fold_names[fold_i]}")
        
        # 分离训练/测试
        train_mask = [i not in test_indices for i in range(len(full_ds))]
        test_mask = [i in test_indices for i in range(len(full_ds))]
        
        # 构建split
        train_seqs = [full_ds[i][0] for i in range(len(full_ds)) if train_mask[i]]
        train_labels = [int(full_ds[i][1]) for i in range(len(full_ds)) if train_mask[i]]
        test_seqs = [full_ds[i][0] for i in range(len(full_ds)) if test_mask[i]]
        test_labels = [int(full_ds[i][1]) for i in range(len(full_ds)) if test_mask[i]]
        
        train_ds = SequenceDataset(train_seqs, train_labels)
        test_ds = SequenceDataset(test_seqs, test_labels)
        
        print(f"  train={len(train_ds)} test={len(test_ds)}")
        
        if len(test_ds) == 0:
            print("  [跳过] 测试集为空")
            continue
        
        train_loader = build_loader(train_ds, args.batch_size, shuffle=True)
        test_loader = build_loader(test_ds, args.batch_size, shuffle=False)
        
        # 类别权重
        cw = get_class_weights(train_ds, device)
        
        # 模型
        model = GRUClassifier(
            input_dim=FEATURE_DIM,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            num_classes=4,
            dropout=args.dropout
        ).to(device)
        
        criterion = AdaptiveFocalLoss(num_classes=4, smoothing=args.smoothing, gamma=args.focal_gamma)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
                                                       lambda ep: lr_cosine_warmup(ep, args.warmup, args.epochs))
        scaler = GradScaler("cuda") if device == "cuda" else None
        
        # 训练
        best_acc = 0.0
        best_state = None
        patience_counter = 0
        
        for ep in range(1, args.epochs + 1):
            tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
            scheduler.step()
            
            # 用训练集acc做早停代理（LOVO模式下没有验证集）
            if tr_acc > best_acc:
                best_acc = tr_acc
                best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= args.patience:
                break
        
        model.load_state_dict(best_state)
        
        # 测试
        _, test_acc, preds, labels = evaluate(model, test_loader, criterion, device)
        all_test_accs.append(test_acc)
        all_test_preds.extend(preds)
        all_test_labels.extend(labels)
        
        print(f"  Fold {fold_i+1} Test Acc: {test_acc:.4f} ({test_acc*100:.1f}%)")
        
        # 逐类
        cm = confusion_matrix(labels, preds, labels=list(range(4)))
        for i, n in enumerate(CLASS_NAMES):
            total = cm[i].sum()
            if total > 0:
                print(f"    {n}: {cm[i,i]}/{total} = {cm[i,i]/total*100:.1f}%")
    
    # LOVO 汇总
    mean_acc = np.mean(all_test_accs) if all_test_accs else 0
    std_acc = np.std(all_test_accs) if all_test_accs else 0
    print(f"\n{'='*60}")
    print(f"  LOVO 汇总:")
    print(f"    平均准确率: {mean_acc:.4f} ({mean_acc*100:.1f}% ± {std_acc*100:.2f}%)")
    print(f"    各折准确率: {[f'{a:.4f}' for a in all_test_accs]}")
    
    # 保存LOVO最佳模型（用全部数据重新训练一次）
    print(f"\n[最终] 使用全部数据训练最终模型...")
    full_train_loader = build_loader(full_ds, args.batch_size, shuffle=True)
    cw = get_class_weights(full_ds, device)
    
    final_model = GRUClassifier(
        input_dim=FEATURE_DIM,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_classes=4,
        dropout=args.dropout
    ).to(device)
    
    final_crit = AdaptiveFocalLoss(num_classes=4, smoothing=args.smoothing, gamma=args.focal_gamma)
    final_opt = torch.optim.AdamW(final_model.parameters(), lr=args.lr, weight_decay=args.wd)
    final_sched = torch.optim.lr_scheduler.LambdaLR(final_opt,
                                                     lambda ep: lr_cosine_warmup(ep, args.warmup, args.epochs))
    
    best_acc = 0.0
    best_state = None
    patience_counter = 0
    
    for ep in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(final_model, full_train_loader, final_crit, final_opt, scaler, device)
        final_sched.step()
        
        if tr_acc > best_acc:
            best_acc = tr_acc
            best_state = copy.deepcopy(final_model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= args.patience:
            break
    
    final_model.load_state_dict(best_state)
    
    os.makedirs(args.save_dir, exist_ok=True)
    save_path = os.path.join(args.save_dir, "gru_best_lovo.pt")
    torch.save(final_model.state_dict(), save_path)
    print(f"  最终模型保存至 {save_path}")
    
    # 汇总配置
    config = {
        "mode": "LOVO",
        "n_folds": len(folds),
        "mean_test_acc": float(mean_acc),
        "std_test_acc": float(std_acc),
        "fold_accuracies": [float(a) for a in all_test_accs],
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "lr": args.lr,
    }
    with open(os.path.join(args.save_dir, "train_config_v2_lovo.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(f"  配置保存至 {args.save_dir}/train_config_v2_lovo.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="GRU Classifier Training v2.1")
    p.add_argument("--data_dir", default="datasets/kp_dataset_v1")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--smoothing", type=float, default=0.1)
    p.add_argument("--focal_gamma", type=float, default=1.5)
    p.add_argument("--save_dir", default="weights")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--augment", type=int, default=5, help="增强模式下的增强倍数")
    train_args = p.parse_args()
    run_training(train_args)
