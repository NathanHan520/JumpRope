"""Jump Counter v1"""
import os, cv2, torch, argparse, warnings, numpy as np
from pathlib import Path; from collections import deque
from ultralytics import YOLO
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")

from utils.detector import JumpDetector
from models.classifier import extract_features, FEATURE_DIM, GRUClassifier
from models.frame_classifier import FrameCrossClassifier

CLASS_NAMES = {0: "OC", 1: "OO", 2: "CO", 3: "CC"}
CLASS_COLORS = {0: (0, 255, 0), 1: (100, 180, 255), 2: (0, 100, 255), 3: (255, 0, 255)}
CLASS_CN = {0: "OverCross", 1: "OverOver", 2: "CrossOver", 3: "CrossCross"}
SKELETON = [(5,7),(7,9),(6,8),(8,10),(5,6),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
POSE_MODEL = "weights/yolov8s-pose.pt"


class Pipeline:
    def __init__(self, device="cuda", threshold=None, cam_mode=False, use_gru=False):
        self.pose = YOLO(POSE_MODEL); self.device = device
        self.fc_model = None
        self.use_gru = use_gru
        self.agg_thresh = threshold if threshold is not None else 0.45

        # Try loading GRU model (optional)
        self.gru_model = None
        gru_path = "weights/gru_best_v2.pt"
        if os.path.exists(gru_path):
            try:
                self.gru_model = GRUClassifier(hidden_dim=128, num_layers=2, dropout=0.3).to(device)
                state = torch.load(gru_path, map_location=device, weights_only=True)
                self.gru_model.load_state_dict(state)
                self.gru_model.eval()
                print(f"  [Model] GRU classifier loaded from {gru_path}")
            except Exception as e:
                print(f"  [Model] GRU load failed: {e}")
        fc_path = "weights/frame_cross.pt"
        if os.path.exists(fc_path):
            try:
                self.fc_model = FrameCrossClassifier().to(device)
                state = torch.load(fc_path, map_location=device, weights_only=True)
                self.fc_model.load_state_dict(state)
                self.fc_model.eval()
                if threshold is None:
                    cfg = "weights/frame_cross.json"
                    if os.path.exists(cfg):
                        import json
                        with open(cfg) as f:
                            self.agg_thresh = json.load(f).get("agg_threshold", 0.45)
                print(f"  [Model] Frame classifier threshold={self.agg_thresh:.2f}")
            except Exception as e:
                print(f"  [Model] Load failed: {e}")

        if cam_mode:
            self.detector = JumpDetector(window=40, jump_std_factor=0.45,
                                         min_jump_frames=3, min_interval=6, smooth_window=2)
        else:
            self.detector = JumpDetector(window=60, jump_std_factor=0.5,
                                         min_jump_frames=2, min_interval=5, smooth_window=3)
        self.counts = {0:0, 1:0, 2:0, 3:0}; self.total = 0
        self.history = deque(maxlen=200)

    def process(self, frame, idx):
        results = self.pose(frame, device=self.device, verbose=False)
        kps = self._get_person(results)
        if kps is None:
            self.detector.update(idx, np.zeros((17, 3), dtype=np.float32))
            return {"kps": None, "action": None, "state": "none", "landed": False, "hip_y": 0, "baseline": 0.5}
        info = self.detector.update(idx, kps)
        action, landed = None, False
        jw = info.get("jump_window")
        if jw is not None:
            landed = True
            seq = self.detector.get_jump_kps_sequence()
            if seq is not None and seq.shape[0] >= 4:
                action = self._classify(seq)
                self.counts[action] += 1; self.total += 1
                self.history.append((action, idx))
                print(f"  [Jump #{self.total}] {CLASS_NAMES[action]} @frame{idx}")
        return {"kps": kps, "action": action, "state": info.get("state", ""),
                "landed": landed, "hip_y": info.get("hip_y", 0), "baseline": info.get("baseline", 0.5)}

    def _get_person(self, results):
        if not results or len(results) == 0: return None
        r = results[0]
        if r.keypoints is None or len(r.keypoints) == 0: return None
        kd = r.keypoints.data
        idx = 0
        if r.boxes is not None and len(r.boxes) > 0:
            idx = int((r.boxes.xyxy[:,2] - r.boxes.xyxy[:,0]).argmax())
        return kd[idx].cpu().numpy().astype(np.float32)

    def _classify(self, seq):
        if self.use_gru and self.gru_model is not None:
            return self._gru_classify(seq)
        T = seq.shape[0]; s1 = T // 3; s2 = 2 * T // 3; thr = self.agg_thresh
        if self.fc_model is not None:
            mc, bc = self._model_prob(seq, s1, s2); mtd = "MODEL"
        else:
            mc = self._rule_count(seq[s1:s2]); bc = self._rule_count(seq[s2:]); mtd = "RULE"
        mo, bo = mc > thr, bc > thr
        print(f"  [{mtd}] T={T} thr={thr:.2f} mid={mc:.2f} back={bc:.2f}")
        if not mo and not bo: return 1
        if mo and not bo: return 2
        if not mo and bo: return 0
        return 3


    def _gru_classify(self, seq):
        """Classify using GRU model"""
        fea = np.zeros((seq.shape[0], FEATURE_DIM), dtype=np.float32)
        for t in range(seq.shape[0]):
            if np.sum(seq[t, :, 2]) > 0:
                fea[t] = extract_features(seq[t])
        lengths = torch.tensor([seq.shape[0]], device=self.device)
        with torch.no_grad():
            logits = self.gru_model(torch.from_numpy(fea).float().to(self.device).unsqueeze(0), lengths)
            pred = logits.argmax(1).item()
        print(f"  [GRU] pred={CLASS_NAMES[pred]}")
        return pred

    def _model_prob(self, seq, s1, s2):
        fea = np.zeros((seq.shape[0], FEATURE_DIM), dtype=np.float32)
        for t in range(seq.shape[0]):
            if np.sum(seq[t, :, 2]) > 0: fea[t] = extract_features(seq[t])
        mid_f = torch.from_numpy(fea[s1:s2]).float().to(self.device)
        back_f = torch.from_numpy(fea[s2:]).float().to(self.device)
        with torch.no_grad():
            return (torch.sigmoid(self.fc_model(mid_f)).mean().item(),
                    torch.sigmoid(self.fc_model(back_f)).mean().item())

    @staticmethod
    def _rule_count(kp_frames):
        crossed, valid = 0, 0
        for t in range(kp_frames.shape[0]):
            kps = kp_frames[t]; lw=kps[9]; rw=kps[10]; ls=kps[5]; rs=kps[6]
            if min(lw[2],rw[2],ls[2],rs[2]) < 0.3: continue
            sw = float(np.linalg.norm(ls[:2] - rs[:2]))
            if sw < 5: continue
            wd = float(np.linalg.norm(lw[:2] - rw[:2])) / sw
            if wd < 0.5 and lw[0] > rs[0] and rw[0] < ls[0]: crossed += 1
            valid += 1
        return crossed / max(valid, 1)


def draw_overlay(frame, kps, result, pipe):
    if kps is None: return frame
    h, w = frame.shape[:2]; xy = kps[:, :2].astype(int); cf = kps[:, 2]
    for p1, p2 in SKELETON:
        if cf[p1] > 0.3 and cf[p2] > 0.3:
            cv2.line(frame, tuple(xy[p1]), tuple(xy[p2]), (0,200,200), 1, cv2.LINE_AA)
    for i in (9, 10):
        if cf[i] > 0.3: cv2.circle(frame, tuple(xy[i]), 5, (0,0,255), -1, cv2.LINE_AA)
    px, py = w - 220, 60
    ov = frame.copy()
    cv2.rectangle(ov, (px-10, py), (px+200, py+220), (20,20,20), -1)
    cv2.addWeighted(ov, 0.7, frame, 0.3, 0, frame)
    cv2.putText(frame, "SCORE", (px+15, py+22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
    cv2.line(frame, (px, py+35), (px+190, py+35), (60,60,60), 1)
    Y = py + 48
    for cid in [0,1,2,3]:
        color = CLASS_COLORS[cid]; cnt = pipe.counts.get(cid, 0)
        cv2.rectangle(frame, (px+5, Y), (px+185, Y+32), (40,40,40), -1)
        cv2.putText(frame, CLASS_NAMES[cid], (px+15, Y+18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.putText(frame, CLASS_CN[cid], (px+15, Y+30), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150,150,150), 1)
        cv2.putText(frame, f"{cnt:2d}", (px+145, Y+20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        Y += 40
    cv2.line(frame, (px, Y), (px+190, Y), (60,60,60), 1)
    cv2.putText(frame, f"TOTAL: {pipe.total}", (px+15, Y+18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,0), 2)
    state = {"ground":"STAND","airborne":"AIR","airborne_peak":"PEAK"}.get(result.get("state",""),"")
    cv2.putText(frame, state, (15, h-15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    return frame


def parse_args():
    p = argparse.ArgumentParser(description="Jump Counter v1")
    p.add_argument("--source", type=str, default=None)
    p.add_argument("--save", action="store_true")
    p.add_argument("--cam-id", type=int, default=0)
    p.add_argument("--threshold", type=float, default=None, help="Cross threshold")
    p.add_argument("--use-gru", action="store_true", help="Use GRU model")
    return p.parse_args()


def run(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 60)
    print("   Jump Counter v1")
    print("=" * 60)
    if device == "cuda": print(f"  GPU: {torch.cuda.get_device_name(0)}")

    is_cam = (args.source is None)
    pipe = Pipeline(device, args.threshold, cam_mode=is_cam, use_gru=args.use_gru)

    if args.source:
        cap = cv2.VideoCapture(args.source)
        tf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        src = Path(args.source).name
    else:
        cap = cv2.VideoCapture(args.cam_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        tf = -1; src = f"cam{args.cam_id}"

    ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ofps = cap.get(cv2.CAP_PROP_FPS) or 30
    print(f"  {ow}x{oh} @ {ofps}fps")
    cv2.namedWindow("Skipping Counter", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Skipping Counter", min(ow, 1920), min(oh, 1080))

    writer = None
    if args.save and args.source:
        os.makedirs("results", exist_ok=True)
        out = os.path.join("results", f"out_{Path(args.source).stem}.mp4")
        writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), ofps, (ow, oh))

    print(f"  Source: {src} ({tf}f)  [Q/ESC]=quit [S]=shot")
    print("-" * 60)

    idx = 0; la = None
    try:
        while True:
            ret, frame = cap.read()
            if not ret: break
            idx += 1; result = pipe.process(frame, idx)
            if result["kps"] is not None:
                draw_overlay(frame, result["kps"], result, pipe)
            if result["landed"] and result["action"] is not None:
                la = (result["action"], idx)
            if la:
                aid, fi = la
                if idx - fi < 60:
                    ov = frame.copy(); alpha = max(0, 1 - (idx - fi) / 60)
                    cv2.putText(ov, f"{CLASS_NAMES[aid]}!", (ow//2-80, oh-120),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2+alpha, CLASS_COLORS[aid], 4)
                    cv2.addWeighted(ov, alpha*0.6, frame, 1-alpha*0.6, 0, frame)
            cv2.putText(frame, f"F{idx}", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
            if writer: writer.write(frame)
            cv2.imshow("Skipping Counter", frame)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27): break
            if k == ord("s"):
                os.makedirs("results", exist_ok=True)
                cv2.imwrite(f"results/shot_{idx:06d}.jpg", frame)
    except KeyboardInterrupt: pass
    finally:
        cap.release()
        if writer: writer.release()
        cv2.destroyAllWindows()

    print(f"\n{'='*60}")
    print(f"  Total: {pipe.total} jumps, {idx} frames")
    for cid in sorted(pipe.counts):
        if pipe.counts[cid] > 0: print(f"  {CLASS_NAMES[cid]}: {pipe.counts[cid]:3d}")
    seq = [CLASS_NAMES[h[0]] for h in pipe.history if h[0] >= 0]
    if seq: print(f"  Seq: {' > '.join(seq)}")
    print("=" * 60)


if __name__ == "__main__":
    run(parse_args())
