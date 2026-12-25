#!/usr/bin/env python3
"""
แยกอารมณ์ positive / negative จาก raw EEG (TGAM) ด้วย Random Forest

ไฟล์นี้แบ่งเป็น 4 ส่วน
  ส่วนที่ 1  ตั้งค่า + อ่านไฟล์
  ส่วนที่ 2  FEATURE        -> features.csv
  ส่วนที่ 3  GRAPH
       ตัวอย่างไว้อธิบาย    -> graph_example_speed.png, graph_example_height.png
       ข้อมูลจริง          -> graph_raw.png, graph_wave_count.png, graph_features.png
  ส่วนที่ 4  RANDOM FOREST  -> model.joblib, graph_result.png

ติดตั้ง:  pip install numpy scipy pandas scikit-learn matplotlib

โฟลเดอร์:
  data/       ไฟล์ไว้ train   (pos_1.csv, neg_1.csv ...)
  test data/  ไฟล์ไว้ test
  output/     ผลลัพธ์ทั้งหมด  (สร้างให้เอง)
  feature.py  ไฟล์นี้

รัน:
  python feature.py            ทำทุกส่วน (feature + graph + train + test)
  python feature.py feature    ทำเฉพาะ feature (ต้องรันใหม่ทุกครั้งที่เพิ่ม/ลบไฟล์)
  python feature.py graph      ทำเฉพาะกราฟ
  python feature.py train      ทำเฉพาะ train
  python feature.py test       ทายไฟล์ในโฟลเดอร์ test data
"""
import glob
import os
import re
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, cross_val_predict


# ======================================================================
#  ส่วนที่ 1: ตั้งค่า + อ่านไฟล์
# ======================================================================

BASE = os.path.dirname(os.path.abspath(__file__))   # โฟลเดอร์ที่ feature.py อยู่
TRAIN_DIR = os.path.join(BASE, "data")
TEST_DIR = os.path.join(BASE, "test data")
OUT = os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)

FS = 512          # TGAM ส่ง raw 512 ค่าต่อวินาที
SKIP_SEC = 5      # ข้ามช่วงต้นของทุกไฟล์
USE_SEC = 50      # ใช้ยาวเท่ากันทุกไฟล์ (วินาที)
WIN_SEC = 4       # 1 window = 4 วินาที
STEP_SEC = 2      # เลื่อนทีละ 2 วินาที
DROP_BAD = False  # True = ทิ้ง window ที่ poor_signal ไม่เป็น 0 (ยังไม่ clean = False)


def load_file(path):
    """อ่าน 1 ไฟล์ -> (raw, poor_signal)"""
    df = pd.read_csv(path)
    raw = pd.to_numeric(df["raw"], errors="coerce").interpolate(limit_direction="both")
    if "poor_signal" in df:
        poor = pd.to_numeric(df["poor_signal"], errors="coerce").bfill().ffill().fillna(0)
    else:
        poor = pd.Series(np.zeros(len(df)))
    return raw.to_numpy(float), poor.to_numpy(float)


def list_files(folder):
    """
    คืนรายการ (path, ชื่อ, label, รอบ)
    รอบ = จับคู่ตามลำดับ: pos ไฟล์แรกคู่ neg ไฟล์แรก ไปเรื่อยๆ (เลขข้ามได้ เช่น neg_4, neg_6)
    """
    out = []
    for path in glob.glob(os.path.join(folder, "*.csv")):
        name = os.path.splitext(os.path.basename(path))[0]
        label = name[:3].lower() if name[:3].lower() in ("pos", "neg") else "?"
        num = re.search(r"\d+", name)
        out.append((path, name, label, int(num.group()) if num else 0))
    if not out:
        sys.exit(f"ไม่เจอไฟล์ .csv ใน {folder}")
    out.sort(key=lambda r: (r[3], r[1]))
    seen, paired = {}, []
    for path, name, label, _ in out:
        seen[label] = seen.get(label, 0) + 1
        paired.append((path, name, label, seen[label]))
    return sorted(paired, key=lambda r: (r[3], r[2]))


def filter_1_30(raw):
    """เหลือเฉพาะ 1-30 Hz เพื่อให้นับลูกคลื่นได้ ไม่นับ noise เล็กๆ"""
    sos = butter(4, [1, 30], btype="band", fs=FS, output="sos")
    return sosfiltfilt(sos, raw - raw.mean())


# ======================================================================
#  ส่วนที่ 2: FEATURE
# ======================================================================

FEATURES = ["step_size", "height_typical", "height_p2p",
            "waves_per_sec", "waves_1_5Hz", "waves_5_10Hz", "wave_hz_spread",
            "shape_skew"]


def wave_hz(seg):
    """
    หา Hz ของคลื่นทีละลูก
    1 ลูก = กราฟตัดเส้น 0 ขาขึ้น จนถึงตัดขาขึ้นครั้งถัดไป
    ลูกที่กว้าง 0.1 วินาที = 10 Hz
    """
    up = np.where((seg[:-1] < 0) & (seg[1:] >= 0))[0]
    return FS / np.diff(up) if len(up) > 1 else np.array([])


def make_features(raw_win, filt_win):
    """คำนวณ 8 feature จาก 1 window"""
    seg = filt_win - filt_win.mean()
    hz = wave_hz(seg)
    sec = len(seg) / FS
    return {
        # --- กลุ่มความสูง ---
        "step_size": np.mean(np.abs(np.diff(raw_win))),              # raw เปลี่ยนต่อจุดเฉลี่ยเท่าไร
        "height_typical": 1.4826 * np.median(np.abs(seg - np.median(seg))),  # ความสูงปกติ (MAD)
        "height_p2p": np.ptp(seg),                                   # สูงสุด - ต่ำสุด
        # --- กลุ่มความเร็ว (นับลูกคลื่น) ---
        "waves_per_sec": len(hz) / sec,                              # จำนวนลูกต่อวินาที
        "waves_1_5Hz": np.sum((hz >= 1) & (hz < 5)) / sec,           # ลูกช้า
        "waves_5_10Hz": np.sum((hz >= 5) & (hz < 10)) / sec,         # ลูกเร็วขึ้นมา
        "wave_hz_spread": np.std(hz) if len(hz) else 0,              # ความเร็วปนกันแค่ไหน
        # --- กลุ่มรูปร่าง ---
        "shape_skew": skew(seg),                                     # ติดลบ = มียอดแหลมลง
    }


def feature_table(folder):
    """ทุกไฟล์ในโฟลเดอร์ -> ตาราง 1 แถวต่อ 1 window"""
    rows = []
    n, step = int(WIN_SEC * FS), int(STEP_SEC * FS)
    for path, name, label, rnd in list_files(folder):
        raw, poor = load_file(path)
        filt = filter_1_30(raw)
        start = int(SKIP_SEC * FS)
        end = min(len(raw), start + int(USE_SEC * FS))
        used = 0
        for s in range(start, end - n + 1, step):
            bad = np.mean(poor[s:s + n] > 0)
            if DROP_BAD and bad > 0:
                continue
            row = {"file": name, "label": label, "round": rnd,
                   "start_sec": s / FS, "bad_signal": round(bad, 3)}
            row.update(make_features(raw[s:s + n], filt[s:s + n]))
            rows.append(row)
            used += 1
        note = "" if end - start >= USE_SEC * FS else f"  ** สั้นกว่า {SKIP_SEC + USE_SEC} วินาที **"
        print(f"  {name}: ยาว {len(raw) / FS:.0f} วินาที -> {used} windows{note}")
    if not rows:
        sys.exit("ไม่มี window ที่ใช้ได้ ไฟล์อาจสั้นเกินไป")
    return pd.DataFrame(rows)


def run_feature():
    print("\n[ส่วนที่ 2] FEATURE")
    df = feature_table(TRAIN_DIR)
    path = os.path.join(OUT, "features.csv")
    df.round(4).to_csv(path, index=False)
    print(f"  ได้ {len(df)} แถว x {len(FEATURES)} feature -> features.csv")
    return df


# ======================================================================
#  ส่วนที่ 3: GRAPH   (ป้ายเป็นอังกฤษ กันฟอนต์ไทยเพี้ยน)
# ======================================================================

COLOR = {"pos": "#1f5fa8", "neg": "#b5532a"}
NAME = {"pos": "Positive", "neg": "Negative"}
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 11,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "legend.frameon": False})


def save(fig, filename):
    fig.savefig(os.path.join(OUT, filename), dpi=200, bbox_inches="tight")
    print(f"  {filename}")
    return fig


# ---------- 3.1 กราฟตัวอย่างคลื่น (ไว้อธิบาย) ----------

SPEED = [("Slow", 1, 5, "#f2c14e"), ("Medium", 5, 10, "#8ecae6"), ("Fast", 10, FS, "#d0d0d0")]


def wave_starts(x):
    """ตำแหน่งที่กราฟตัดเส้น 0 ขาขึ้น = จุดเริ่มของแต่ละลูก"""
    return np.where((x[:-1] < 0) & (x[1:] >= 0))[0]


def used_part(path):
    """ช่วงเดียวกับที่ใช้ทำ feature -> (raw, หลังกรอง 1-30 Hz, poor_signal)"""
    raw, poor = load_file(path)
    cut = slice(int(SKIP_SEC * FS), int((SKIP_SEC + USE_SEC) * FS))
    return raw[cut], filter_1_30(raw)[cut], poor[cut]


def pick_second(x, poor):
    """หา 1 วินาทีที่นิ่งที่สุด และมีคลื่นครบทั้งช้า กลาง เร็ว"""
    best, best_score = 0, None
    for s in range(0, len(x) - FS, FS // 8):
        if poor[s:s + FS].any():
            continue
        seg = x[s:s + FS] - x[s:s + FS].mean()
        hz = wave_hz(seg)
        kinds = sum(np.any((hz >= lo) & (hz < hi)) for _, lo, hi, _ in SPEED)
        score = (kinds, -np.ptp(seg))
        if best_score is None or score > best_score:
            best, best_score = s, score
    return best


def pick_wave(x, lo, hi):
    """หา 1 ลูกที่หน้าตาชัดที่สุดในช่วง lo-hi Hz (คล้ายคลื่น sine มากสุด)"""
    up, best, best_r = wave_starts(x), None, -1
    for a, b in zip(up[:-1], up[1:]):
        if not lo <= FS / (b - a) < hi or np.ptp(x[a:b]) < 40:
            continue
        r = np.corrcoef(x[a:b], np.sin(np.linspace(0, 2 * np.pi, b - a)))[0, 1]
        if r > best_r:
            best, best_r = (a, b), r
    return best


def graph_example_speed():
    """ตัวอย่าง 1: 1 ลูกคืออะไร นับเป็น Hz ยังไง"""
    path, name = next(f[:2] for f in list_files(TRAIN_DIR) if f[2] == "neg")
    _, x, poor = used_part(path)
    fig = plt.figure(figsize=(8, 7.6), layout="constrained")
    grid = fig.add_gridspec(3, 3, height_ratios=[0.8, 1.15, 1.1])

    # (1) คลื่นในอุดมคติ
    a = fig.add_subplot(grid[0, :])
    t = np.arange(FS + 1) / FS
    a.plot(t, np.sin(2 * np.pi * 10 * t), color="0.25", lw=1.4)
    for k in range(10):
        a.axvspan(k / 10, (k + 1) / 10, color="#8ecae6", alpha=0.55 if k % 2 == 0 else 0.2, lw=0)
        a.text(k / 10 + 0.05, 1.25, str(k + 1), ha="center", va="center", fontsize=9)
    a.set(xlim=(0, 1), ylim=(-1.3, 1.6), yticks=[],
          title="1. Drawn example (not data): 10 waves in 1 second = 10 Hz")

    # (2) ข้อมูลจริง 1 วินาที
    a = fig.add_subplot(grid[1, :])
    s = pick_second(x, poor)
    seg = x[s:s + FS] - x[s:s + FS].mean()
    up, top = wave_starts(seg), np.abs(seg).max()
    a.axhline(0, color="0.5", lw=0.8)
    a.plot(np.arange(FS) / FS, seg, color=COLOR["neg"], lw=1.6)
    seen = set()
    for b, c in zip(up[:-1], up[1:]):
        hz = FS / (c - b)
        kind, lo, hi, col = next(k for k in SPEED if k[1] <= hz < k[2])
        label = None if kind in seen else f"{kind} ({lo}-{hi} Hz)" if hi < FS else f"{kind} ({lo}+ Hz)"
        seen.add(kind)
        a.axvspan(b / FS, c / FS, color=col, alpha=0.65, lw=0, label=label)
        a.axvline(b / FS, color="white", lw=1.5)
        a.text((b + c) / 2 / FS, 1.2 * top, f"{hz:.0f}", ha="center", va="center", fontsize=9)
    a.set(xlim=(0, 1), ylim=(-1.15 * top, 1.4 * top), ylabel="Raw, 1-30 Hz", xlabel="Time (s)",
          title=f"2. Real data, {name}: {len(up) - 1} whole waves, number = Hz of that wave")
    h, lab = a.get_legend_handles_labels()
    order = sorted(range(len(lab)), key=lambda i: [k[0] for k in SPEED].index(lab[i].split()[0]))
    a.legend([h[i] for i in order], [lab[i] for i in order],
             loc="upper center", bbox_to_anchor=(0.5, -0.27), ncols=3)

    # (3) ลูกเดี่ยวๆ จากข้อมูลจริง
    axes = [fig.add_subplot(grid[2, k]) for k in range(3)]
    for a, (kind, lo, hi, col), target in zip(axes, SPEED, [(2.5, 4.5), (6, 9), (12, 20)]):
        w = pick_wave(x, *target)
        if w is None:
            a.axis("off")
            continue
        b, c = w
        pad = int(0.04 * FS)
        i = np.arange(max(0, b - pad), min(len(x), c + pad))
        a.axhline(0, color="0.5", lw=0.8)
        a.plot((i - b) / FS, x[i], color="0.7", lw=1.2)
        a.axvspan(0, (c - b) / FS, color=col, alpha=0.65, lw=0)
        a.plot(np.arange(c - b + 1) / FS, x[b:c + 1], color=COLOR["neg"], lw=2)
        h = np.abs(x[b:c + 1]).max()
        a.annotate("", (0, -1.35 * h), ((c - b) / FS, -1.35 * h),
                   arrowprops=dict(arrowstyle="<->", color="black", lw=1.2, shrinkA=0, shrinkB=0))
        sec = (c - b) / FS
        a.set(xlim=(-0.05, 0.45), ylim=(-1.7 * h, 1.3 * h), xlabel="Time (s)",
              title=f"3. {kind}: 1 / {sec:.2f} s = {1 / sec:.0f} Hz")
    axes[0].set_ylabel("Raw, 1-30 Hz")
    return save(fig, "graph_example_speed.png")


def graph_example_height():
    """ตัวอย่าง 2: ความสูงวัดจากตรงไหน (pos เทียบ neg สเกลเดียวกัน)"""
    files = list_files(TRAIN_DIR)
    n, step = int(WIN_SEC * FS), int(STEP_SEC * FS)
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.2), sharey="row", layout="constrained")
    for j, lab in enumerate(("pos", "neg")):
        path, name = next(f[:2] for f in files if f[2] == lab)
        raw, x, _ = used_part(path)
        # เลือก window ที่ความสูงใกล้ค่ากลางของไฟล์ที่สุด = ตัวแทนของไฟล์นั้น
        starts = list(range(0, len(x) - n + 1, step))
        p2p = np.array([np.ptp(x[s:s + n]) for s in starts])
        s = starts[int(np.argmin(np.abs(p2p - np.median(p2p))))]
        seg, r = x[s:s + n] - x[s:s + n].mean(), raw[s:s + n]
        f = make_features(r, x[s:s + n])
        t = np.arange(n) / FS

        a = ax[0, j]
        mid = np.median(seg)
        a.axhspan(mid - f["height_typical"], mid + f["height_typical"], color="#f2c14e", alpha=0.6, lw=0)
        a.plot(t, seg, color=COLOR[lab], lw=0.9)
        a.hlines([seg.max(), seg.min()], 0, 4.25, color="0.4", lw=0.8, ls=":")
        a.annotate("", (4.25, seg.min()), (4.25, seg.max()),
                   arrowprops=dict(arrowstyle="<->", color="black", lw=1.3, shrinkA=0, shrinkB=0))
        a.set(xlim=(-0.1, 4.45), xticks=range(5), xlabel="Time (s)",
              title=f"{name}\narrow: height_p2p = {f['height_p2p']:.0f}\n"
                    f"yellow band: height_typical = {f['height_typical']:.0f}")
        a.margins(y=0.06)

        # ซูม 0.05 วินาที: ค่า raw กระโดดจากจุดหนึ่งไปจุดถัดไปเท่าไร
        a, k = ax[1, j], 26
        jump = np.abs(np.diff(r))
        local = np.array([jump[i:i + k - 1].mean() for i in range(n - k)])
        i = int(np.argmin(np.abs(local - f["step_size"])))
        z = r[i:i + k] - r[i:i + k].mean()
        a.plot(np.arange(k) / FS * 1000, z, "-o", color=COLOR[lab], ms=4, lw=1)
        a.set(xlabel="Time (thousandths of a second)",
              title=f"Zoom on raw values\nstep_size = {f['step_size']:.0f} per dot-to-dot jump")
        a.margins(0.04, 0.08)
    ax[0, 0].set_ylabel("Raw, 1-30 Hz")
    ax[1, 0].set_ylabel("Raw value, centred")
    return save(fig, "graph_example_height.png")


# ---------- 3.2 กราฟจากข้อมูลจริงทุกไฟล์ ----------

def graph_raw():
    """ข้อมูลจริง 1: raw 8 วินาทีช่วงกลางของทุกไฟล์ สเกลเดียวกัน"""
    files = [f for f in list_files(TRAIN_DIR) if f[2] != "?"]
    side = {lab: [f for f in files if f[2] == lab] for lab in ("pos", "neg")}
    n = max(len(v) for v in side.values())
    fig, ax = plt.subplots(n, 2, figsize=(7, 1.5 * n), sharex=True, sharey=True,
                           squeeze=False, layout="constrained")
    for j, lab in enumerate(("pos", "neg")):
        for i in range(n):
            if i >= len(side[lab]):
                ax[i, j].axis("off")
                continue
            raw, _ = load_file(side[lab][i][0])
            seg = raw[len(raw) // 2:][:8 * FS]
            ax[i, j].plot(np.arange(len(seg)) / FS, seg, lw=0.6, color=COLOR[lab])
            ax[i, j].set_title(side[lab][i][1])
            ax[i, j].margins(0.04)
    for a in ax[-1]:
        a.set_xlabel("Time (s)")
    fig.supylabel("Raw sensor value", fontsize=11)
    return save(fig, "graph_raw.png")


def graph_wave_count():
    """ข้อมูลจริง 2: นับลูกคลื่นใน 1 วินาที -> Hz"""
    files = list_files(TRAIN_DIR)
    fig, ax = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True, layout="constrained")
    for a, lab in zip(ax, ("pos", "neg")):
        path, name = next(f[:2] for f in files if f[2] == lab)
        x = filter_1_30(load_file(path)[0])
        seg = x[len(x) // 2:][:FS]
        seg = seg - seg.mean()
        up = np.where((seg[:-1] < 0) & (seg[1:] >= 0))[0]
        t = np.arange(len(seg)) / FS
        a.axhline(0, color="0.6", lw=0.8)
        a.plot(t, seg, lw=1.4, color=COLOR[lab])
        a.plot(t[up], np.zeros(len(up)), "o", ms=6, color="black", mfc="white", zorder=3)
        a.set_title(f"{name}: {len(up)} waves start in 1 s, about {len(up)} Hz")
        a.set_ylabel("Raw, 1-30 Hz")
        a.margins(0.04, 0.08)
    ax[-1].set_xlabel("Time (s)      circle = start of a wave")
    return save(fig, "graph_wave_count.png")


def graph_features(df):
    """ข้อมูลจริง 3: เทียบ 8 feature  จุดใหญ่ = 1 ไฟล์ (ค่ากลาง), จุดจาง = 1 window"""
    df = df[df["label"] != "?"]
    fig, axes = plt.subplots(2, 4, figsize=(9.5, 5.4), layout="constrained")
    rng = np.random.default_rng(0)
    for a, feat in zip(axes.flat, FEATURES):
        for x, lab in enumerate(("pos", "neg")):
            d = df[df["label"] == lab]
            a.plot(x + rng.uniform(-0.3, 0.3, len(d)), d[feat], ".", ms=3,
                   color=COLOR[lab], alpha=0.25, zorder=1)
            g = d.groupby("file").agg(v=(feat, "median"), bad=("bad_signal", "mean")).sort_values("v")
            pos = x + np.linspace(-0.2, 0.2, len(g)) if len(g) > 1 else [x]
            for xi, v, bad in zip(pos, g["v"], g["bad"]):
                a.plot(xi, v, "o" if lab == "pos" else "s", ms=8, color=COLOR[lab], zorder=3,
                       mfc="white" if bad > 0.10 else COLOR[lab], mew=1.6)
            a.hlines(g["v"].median(), x - 0.36, x + 0.36, color="black", lw=2, zorder=2)
        a.set_xticks([0, 1], [NAME["pos"], NAME["neg"]])
        a.set_xlim(-0.55, 1.55)
        lo, hi = df[feat].quantile([0.01, 0.99])          # กันค่าโดดไม่กี่จุดบีบกราฟ
        a.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
        a.set_title(feat)
    fig.supxlabel("Large mark = one recording (median), open = poor signal over 10% of the time, "
                  "faint dot = one 4-s window, line = group median\n"
                  "(a few extreme windows fall outside the plot)", fontsize=9)
    return save(fig, "graph_features.png")


def run_graph(df=None):
    print("\n[ส่วนที่ 3] GRAPH")
    figs = [graph_example_speed(), graph_example_height(),
            graph_raw(), graph_wave_count(), graph_features(read_features() if df is None else df)]
    for f in figs:
        plt.close(f)


# ======================================================================
#  ส่วนที่ 4: RANDOM FOREST
# ======================================================================

def read_features():
    path = os.path.join(OUT, "features.csv")
    return pd.read_csv(path) if os.path.exists(path) else run_feature()


def new_forest():
    return RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=5,
                                  class_weight="balanced", random_state=0, n_jobs=-1)


def graph_result(y, pred, files, importance):
    """ผลโมเดล: ผลทาย + feature ที่โมเดลใช้"""
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.9), layout="constrained")
    cm = confusion_matrix(y, pred, labels=["pos", "neg"])
    ax[0].imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum(axis=1).max())
    for i in range(2):
        for j in range(2):
            ax[0].text(j, i, cm[i, j], ha="center", va="center", fontsize=11,
                       color="white" if cm[i, j] > 0.55 * cm.sum(axis=1).max() else "black")
    ax[0].set_xticks([0, 1], ["Positive", "Negative"])
    ax[0].set_yticks([0, 1], ["Positive", "Negative"])
    ax[0].set(xlabel="Predicted", ylabel="True", title="Windows in held-out rounds")
    for s in ax[0].spines.values():
        s.set_visible(False)

    acc = pd.DataFrame({"file": files, "ok": np.asarray(y) == pred}).groupby("file")["ok"].mean() * 100
    acc = acc.sort_index(ascending=False)
    ax[1].barh(acc.index, acc, color=[COLOR[n[:3].lower()] for n in acc.index])
    ax[1].axvline(50, color="black", lw=1, ls="--")
    ax[1].set(xlim=(0, 104), xlabel="Windows right (%), dashed = guessing", title="Each recording")

    imp = importance.sort_values()
    ax[2].barh(imp.index, imp, color="0.45")
    ax[2].set(xlabel="Importance", title="What the forest uses")
    return save(fig, "graph_result.png")


def show_score(y, pred, files, title):
    """พิมพ์ตารางผลใน terminal: Accuracy, Precision, Recall, F1, Confusion matrix, รายไฟล์"""
    y, pred = np.asarray(y), np.asarray(pred)
    labels = ["pos", "neg"]
    p, r, f1, n = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    line = "  " + "-" * 52

    print(f"\n  === {title} ===")
    print(f"  Accuracy = {accuracy_score(y, pred):.1%}   (เดาสุ่ม = 50%)")
    print(line)
    print("  อารมณ์        Precision    Recall        F1   windows")   # จัดช่องเองเพราะสระ/การันต์ไทยกินที่ไม่เท่ากัน
    print(line)
    for k, lab in enumerate(labels):
        print(f"  {NAME[lab]:<11}{p[k]:>11.2f}{r[k]:>10.2f}{f1[k]:>10.2f}{n[k]:>10d}")
    print(line)
    print(f"  {'Average':<11}{p.mean():>11.2f}{r.mean():>10.2f}{f1.mean():>10.2f}{n.sum():>10d}")

    cm = confusion_matrix(y, pred, labels=labels)
    print("\n  Confusion matrix     ทาย Positive   ทาย Negative")
    print(f"  จริง Positive   {cm[0, 0]:>12d}{cm[0, 1]:>15d}")
    print(f"  จริง Negative   {cm[1, 0]:>12d}{cm[1, 1]:>15d}")

    print("\n  ทายถูกรายไฟล์")
    for name, g in pd.DataFrame({"file": files, "ok": y == pred}).groupby("file"):
        print(f"    {name:<8}{g['ok'].mean():>6.0%}  ({g['ok'].sum()}/{len(g)} windows)")
    print()


def run_train(df=None):
    print("\n[ส่วนที่ 4] RANDOM FOREST")
    df = read_features() if df is None else df
    df = df[df["label"] != "?"].reset_index(drop=True)
    if df.groupby("label")["round"].nunique().reindex(["pos", "neg"]).fillna(0).min() < 2:
        sys.exit("  ต้องมี pos และ neg อย่างน้อยอย่างละ 2 ไฟล์")
    # กัน 1 รอบ (pos_x + neg_x) ออกไปทดสอบทีละรอบ โมเดลจึงไม่เคยเห็นไฟล์ที่ใช้วัดผล
    cv = GroupKFold(n_splits=df["round"].nunique())
    pred = cross_val_predict(new_forest(), df[FEATURES], df["label"], groups=df["round"], cv=cv)
    show_score(df["label"], pred, df["file"], "ผล TRAIN (วัดกับไฟล์ที่กันออกทีละรอบ)")

    model = new_forest().fit(df[FEATURES], df["label"])
    importance = pd.Series(model.feature_importances_, FEATURES)
    joblib.dump(model, os.path.join(OUT, "model.joblib"))
    print("  model.joblib")
    plt.close(graph_result(df["label"], pred, df["file"], importance))


def run_test():
    print("\n[TEST] ทายไฟล์ในโฟลเดอร์ test data")
    path = os.path.join(OUT, "model.joblib")
    if not os.path.exists(path):
        sys.exit("  ยังไม่มีโมเดล ให้รัน train ก่อน")
    model = joblib.load(path)
    df = feature_table(TEST_DIR)
    df["pred"] = model.predict(df[FEATURES])
    for name, g in df.groupby("file"):
        share = np.mean(g["pred"] == "pos")
        print(f"  {name}: ทาย {'POSITIVE' if share >= 0.5 else 'NEGATIVE'} "
              f"({max(share, 1 - share):.0%} ของ {len(g)} windows)")
    known = df[df["label"] != "?"]
    if len(known):
        show_score(known["label"], known["pred"], known["file"], "ผล TEST (ไฟล์ใน test data)")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "all":
        table = run_feature()
        run_graph(table)
        run_train(table)
        if glob.glob(os.path.join(TEST_DIR, "*.csv")):
            run_test()
    elif mode in ("feature", "graph", "train", "test"):
        {"feature": run_feature, "graph": run_graph, "train": run_train, "test": run_test}[mode]()
    else:
        print(__doc__)
    if mode in ("all", "feature", "graph", "train"):
        print(f"\nไฟล์ทั้งหมดอยู่ที่ {os.path.abspath(OUT)}")