"""
跳频检测器 — 臀部Y坐标状态机 + 手腕轨迹分析
v1: 变长序列, 保留原始跳帧数; 支持手腕过绳时刻检测
"""

import numpy as np
from collections import deque


class JumpDetector:
    def __init__(self, window=60, jump_std_factor=0.5, min_jump_frames=1, min_interval=2,
                 smooth_window=3):
        self.window = window
        self.jump_std_factor = jump_std_factor
        self.min_jump_frames = min_jump_frames
        self.min_interval = min_interval
        self.smooth_window = smooth_window

        self.smoothed_buffer = deque(maxlen=window)
        self.raw_buffer = deque(maxlen=window)
        self.state = "ground"
        self.airborne_frames = 0
        self.airborne_start_idx = None
        self.airborne_peak_idx = None
        self.airborne_min_y = float("inf")
        self.last_peak_frame = -min_interval
        self.jump_peaks = []
        self._kps_buffer = []
        self._pending_jump = None
        self.baseline = None
        self.std = 0.01
        self._initialized = False
        self.latest_smoothed = 0.5
        self._last_completed_buffer = None
        self._ground_history = deque(maxlen=window)
        self._ground_kps = deque(maxlen=15)
        self._raw_below_count = 0

        # 运动学 (仅可视化)
        self._vel_hist = deque(maxlen=10)
        self._velocity = 0.0
        self._acceleration = 0.0
        self._vel_history = deque(maxlen=5)
        self._accel_history = deque(maxlen=5)

    def update(self, frame_idx, kps):
        body_y = self._get_body_center(kps)  # 髋+膝+踝 三点中心
        out = {"state": self.state, "is_jump_peak": False,
               "jump_window": None, "hip_y": body_y,
               "baseline": self.baseline if self._initialized else 0,
               "velocity": self._velocity, "acceleration": self._acceleration}
        if body_y is None:
            self._cleanup_stuck()
            return out

        self.raw_buffer.append(body_y)
        self._vel_hist.append(body_y)

        if len(self.raw_buffer) >= 3:
            self.latest_smoothed = float(np.mean(list(self.raw_buffer)[-self.smooth_window:]))
        else:
            self.latest_smoothed = body_y
        self.smoothed_buffer.append(self.latest_smoothed)

        self._calc_kinematics()

        if self._initialized and self.state == "ground":
            self._ground_history.append(body_y)
            if kps is not None and kps.shape == (17, 3) and np.sum(kps[:, 2]) > 1.0:
                self._ground_kps.append(kps.copy())

        if not self._initialized:
            if len(self.smoothed_buffer) >= 10:
                buf = list(self.smoothed_buffer)
                self.baseline = float(np.median(buf))
                self.std = max(0.3, float(np.std(buf)))
                self._initialized = True
            else:
                self.baseline = body_y if self.baseline is None else self.baseline * 0.9 + body_y * 0.1
                return out

        if len(self._ground_history) >= 10:
            self.baseline = float(np.median(list(self._ground_history)))
        else:
            self.baseline = float(np.median(list(self.smoothed_buffer)))

        if len(self._ground_history) >= 10:
            self.std = max(0.2, float(np.std(list(self._ground_history))))
        else:
            self.std = max(0.3, float(np.std(list(self.smoothed_buffer))))

        is_airborne = self._is_airborne()
        raw_threshold = self.baseline - self.std * self.jump_std_factor * 1.5
        if body_y < raw_threshold:
            self._raw_below_count += 1
        else:
            self._raw_below_count = 0
        is_airborne = is_airborne or (self._raw_below_count >= 2)

        if is_airborne:
            self._on_airborne(frame_idx, kps)
        else:
            self._on_ground(frame_idx, kps)

        if self._pending_jump is not None:
            s, p, e, _ = self._pending_jump
            out["jump_window"] = (s, p, e)
            self._pending_jump = None

        out["state"] = self.state
        out["is_jump_peak"] = (self.state == "airborne_peak")
        self._cleanup_stuck()
        return out

    def get_jump_kps_sequence(self):
        """
        返回本次跳的原始关键点序列 (T, 17, 3)。
        T = 实际帧数, 不做任何缩放/截断。
        """
        if self._last_completed_buffer is None or len(self._last_completed_buffer) == 0:
            return None
        buf = self._last_completed_buffer
        # 截掉起跳前的地面帧前缀 (只保留空中阶段)
        # 找到第一个臀部明显抬升的帧
        start = 0
        if len(buf) > 3:
            for i in range(min(5, len(buf) - 1)):
                if buf[i][11, 2] > 0.2 and buf[i][12, 2] > 0.2:
                    start = i
                    break
        return np.stack(buf[start:])

    def get_wrist_moments(self):
        """
        找到本次跳中手腕的两次"低点" (过绳时刻)。
        返回 [(frame_idx, left_wrist_y, right_wrist_y), ...]
        通常有 2 个低点对应两次过绳。
        """
        if self._last_completed_buffer is None or len(self._last_completed_buffer) == 0:
            return None, None
        buf = self._last_completed_buffer
        T = len(buf)

        # 收集有效帧的手腕Y坐标
        lw_y, rw_y = [], []
        valid_indices = []
        for t in range(T):
            if buf[t][9, 2] > 0.2 and buf[t][10, 2] > 0.2:
                valid_indices.append(t)
                lw_y.append(buf[t][9, 1])
                rw_y.append(buf[t][10, 1])

        if len(valid_indices) < 4:
            return None, None

        lw_y = np.array(lw_y); rw_y = np.array(rw_y)

        # 平滑
        def smooth(y, w=2):
            return np.convolve(y, np.ones(w) / w, mode='same')

        lw_s = smooth(lw_y); rw_s = smooth(rw_y)
        # 平均腕Y
        avg_wrist = (lw_s + rw_s) / 2.0

        # 找局部最低点 (过绳时刻手腕在最低位置)
        from scipy.signal import argrelextrema
        try:
            local_mins = argrelextrema(avg_wrist, np.less, order=3)[0]
        except Exception:
            # fallback: 手动找
            local_mins = []
            for i in range(2, len(avg_wrist) - 2):
                if avg_wrist[i] < avg_wrist[i - 1] and avg_wrist[i] < avg_wrist[i - 2] \
                        and avg_wrist[i] < avg_wrist[i + 1] and avg_wrist[i] < avg_wrist[i + 2]:
                    local_mins.append(i)

        if len(local_mins) == 0:
            # 至少返回整段的中点
            mid = len(valid_indices) // 2
            local_mins = [mid]

        # 通常取前两个最低点 (对应两次过绳)
        # 按深度排序, 取最深的两个
        depths = [(i, avg_wrist[i]) for i in local_mins]
        depths.sort(key=lambda x: x[1])

        # 按时序排列
        pass_moments = []
        for idx, val in sorted(depths[:2], key=lambda x: x[0]):
            t = valid_indices[idx]
            pass_moments.append({
                "frame": t,
                "lw_y": lw_y[idx],
                "rw_y": rw_y[idx],
                "avg_wrist_y": val,
            })

        return pass_moments, np.stack(buf)

    def _calc_kinematics(self):
        h = list(self._vel_hist)
        if len(h) < 3: return
        self._velocity = (h[-1] - h[-3]) / 2.0
        self._vel_history.append(self._velocity)
        vl = list(self._vel_history)
        if len(vl) >= 3:
            self._acceleration = (vl[-1] - vl[-3]) / 2.0
        elif len(vl) >= 2:
            self._acceleration = vl[-1] - vl[-2]
        self._accel_history.append(self._acceleration)

    def _get_body_center(self, kps):
        """只用髋部Y坐标, 最稳定"""
        if kps is None or kps.shape != (17, 3): return None
        if kps[11, 2] > 0.2 and kps[12, 2] > 0.2: return (kps[11, 1] + kps[12, 1]) / 2.0
        if kps[11, 2] > 0.2: return kps[11, 1]
        if kps[12, 2] > 0.2: return kps[12, 1]
        if kps[0, 2] > 0.2: return kps[0, 1] + 150
        if kps[5, 2] > 0.2 or kps[6, 2] > 0.2:
            ys = [kps[5, 1]] if kps[5, 2] > 0.2 else []
            if kps[6, 2] > 0.2: ys.append(kps[6, 1])
            return np.mean(ys) + 80 if ys else None
        return None

    def _is_airborne(self):
        return self.latest_smoothed < self.baseline - self.std * self.jump_std_factor

    def _on_airborne(self, frame_idx, kps):
        if self.state == "ground":
            gf = list(self._ground_kps)
            if len(gf) > 8: gf = gf[-8:]
            self._kps_buffer = [f for f in gf if f is not None]
            self._ground_kps.clear()
            self.state = "airborne"; self.airborne_frames = 1
            self.airborne_start_idx = frame_idx - max(2, self.min_jump_frames)
            self.airborne_peak_idx = frame_idx; self.airborne_min_y = self.latest_smoothed
        else:
            self.airborne_frames += 1
            if self.latest_smoothed < self.airborne_min_y:
                self.airborne_min_y = self.latest_smoothed
                self.airborne_peak_idx = frame_idx
                self.state = "airborne_peak"
        self._kps_buffer.append(kps.copy())
        if len(self._kps_buffer) > 90: self._kps_buffer = self._kps_buffer[-60:]

    def _on_ground(self, frame_idx, kps):
        if self.state in ("airborne", "airborne_peak"):
            is_valid = self.airborne_frames >= self.min_jump_frames
            if self.airborne_peak_idx is not None:
                is_interval = (self.airborne_peak_idx - self.last_peak_frame >= self.min_interval)
            else:
                is_interval = (frame_idx - self.last_peak_frame >= self.min_interval)
            if is_valid and is_interval:
                self.jump_peaks.append(self.airborne_peak_idx)
                self.last_peak_frame = self.airborne_peak_idx
                self._last_completed_buffer = list(self._kps_buffer)
                self._pending_jump = (self.airborne_start_idx, self.airborne_peak_idx,
                                     frame_idx, self._last_completed_buffer)
            self.state = "ground"; self.airborne_frames = 0
            self.airborne_start_idx = None; self.airborne_peak_idx = None
            self.airborne_min_y = float("inf"); self._kps_buffer = []
        else:
            self._pending_jump = None

    def _cleanup_stuck(self):
        if self.state in ("airborne", "airborne_peak") and self.airborne_frames > 90:
            self.state = "ground"; self.airborne_frames = 0
            self.airborne_start_idx = None; self.airborne_peak_idx = None
            self.airborne_min_y = float("inf"); self._kps_buffer = []
