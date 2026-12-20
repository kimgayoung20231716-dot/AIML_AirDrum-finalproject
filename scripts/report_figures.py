"""보고서용 그림을 results/figures에 만든다. run_study.py, pose_models.py, count_on_videos.py 이후 실행한다.

python scripts/report_figures.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "figures"
NAVY, TEAL, MUTED, LINE, RED, SAND = "#112D4A", "#007F79", "#53697E", "#D8E4EC", "#BB482A", "#E3B23C"
MODEL_NAME = {"mlp": "Baseline MLP", "mean": "Mean MLP", "geom": "Distance MLP"}
COLORS = {"mlp": "#9AAFC2", "mean": "#4F6D8A", "geom": TEAL}
ORDER = ("KICK", "SNARE", "CYMBAL")
COND = ("정면", "멀리", "가까이", "옆으로 회전", "앞으로 기울임")
COND_EN = ("Front", "Far", "Near", "Side turn", "Tilt fwd")

for name in ("Malgun Gothic", "Noto Sans CJK KR", "NanumGothic"):
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({"axes.unicode_minus": False, "axes.edgecolor": LINE, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=LINE)
    ax.set_axisbelow(True)


def cv_conditions():
    data = rows(RES / "pose_models" / "conditions.csv")
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
    w = 0.26
    for j, kind in enumerate(("mlp", "mean", "geom")):
        acc = [next(int(r["correct"]) for r in data if r["model"] == kind and r["condition"] == c) for c in COND]
        x = np.arange(5) + (j - 1) * w
        ax.bar(x, acc, w * 0.92, color=COLORS[kind], label=MODEL_NAME[kind])
        for xi, a in zip(x, acc):
            ax.text(xi, a + 0.08, f"{a}", ha="center", fontsize=9, color=NAVY)
    ax.set_xticks(range(5), [f"{k}\n{e}" for k, e in zip(COND, COND_EN)], fontsize=10)
    ax.set_ylim(0, 6.8)
    ax.set_yticks(range(0, 7, 2))
    ax.set_ylabel("맞힌 영상 수 / 6")
    clean(ax)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "cv_conditions.png", bbox_inches="tight")
    plt.close(fig)


def confusion(ax, pairs, title):
    m = np.zeros((3, 3), int)
    for a, p in pairs:
        m[ORDER.index(a), ORDER.index(p)] += 1
    ax.imshow(np.where(np.eye(3, dtype=bool), 1, 0.08 * (m > 0)), cmap="Blues", vmin=0, vmax=1.15)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, m[i, j], ha="center", va="center", fontsize=17, weight="bold",
                    color="white" if i == j else (RED if m[i, j] else NAVY))
    ax.set_xticks(range(3), ["1개\nKICK", "2개\nSNARE", "3개\nCYMBAL"], fontsize=9)
    ax.set_yticks(range(3), ["1개 KICK", "2개 SNARE", "3개 CYMBAL"], fontsize=9)
    ax.set_xlabel("예측", fontsize=9)
    ax.set_title(title, fontsize=11.5, color=NAVY, weight="bold", loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def cv_confusion():
    data = rows(RES / "pose_models" / "predictions.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), dpi=200)
    for ax, kind in zip(axes, ("mlp", "mean", "geom")):
        pairs = [(r["actual"], r["predicted"]) for r in data if r["model"] == kind]
        ok = sum(a == p for a, p in pairs)
        confusion(ax, pairs, f"{MODEL_NAME[kind]}  {ok}/{len(pairs)}")
    axes[0].set_ylabel("실제", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "cv_confusion.png", bbox_inches="tight")
    plt.close(fig)


def confidence():
    first = rows(RES / "runs" / "exp_first" / "geom" / "test_predictions.csv")
    final = rows(RES / "geom" / "test_predictions.csv")
    names = [r["source"].split("/")[1].split(".")[0] for r in first]
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=200)
    x = np.arange(len(names))
    ax.bar(x - 0.2, [float(r["confidence"]) for r in first], 0.38, color="#9AAFC2", label="저장 기준 first (6에폭)")
    ax.bar(x + 0.2, [float(r["confidence"]) for r in final], 0.38, color=TEAL, label="저장 기준 loss (30에폭)")
    ax.axhline(1 / 3, color=RED, ls="--", lw=1)
    ax.text(len(names) - 0.5, 1 / 3 + 0.02, "무작위 1/3", color=RED, fontsize=9, ha="right")
    ax.axhline(0.55, color=MUTED, ls=":", lw=1)
    ax.text(len(names) - 0.5, 0.57, "연주 확률 기준 0.55", color=MUTED, fontsize=9, ha="right")
    ax.set_xticks(x, names, fontsize=8.5, rotation=0)
    ax.set_ylim(0, 1)
    ax.set_ylabel("정답 악기의 평균 확률")
    clean(ax)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.15), fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "confidence.png", bbox_inches="tight")
    plt.close(fig)


def count_strip():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from count_on_videos import frames
    from finger_count import PATTERNS, finger_pattern

    items = [("KICK", "KICK_13", "KICK_13  ·  앞으로 기울임  ·  정답 1개"),
             ("SNARE", "SNARE_14", "SNARE_14  ·  앞으로 기울임  ·  정답 2개"),
             ("CYMBAL", "CYMBAL_12", "CYMBAL_12  ·  옆으로 회전  ·  정답 3개")]
    cmap = {0: "#CBD5DF", 1: "#4F6D8A", 2: SAND, 3: TEAL, 4: "#8E5BA8", "?": "#F2F2F2"}
    fig, axes = plt.subplots(3, 1, figsize=(10, 3.6), dpi=200, sharex=True)
    for ax, (lab, name, title) in zip(axes, items):
        xyz = frames(ROOT / "data" / "raw_keypoints" / lab / f"{name}.webm.npz")
        pats = [PATTERNS.get(finger_pattern(p), "?") for p in xyz]
        for i, c in enumerate(pats):
            ax.add_patch(plt.Rectangle((i, 0), 1, 1, color=cmap[c], lw=0))
            if c not in ("?",) and (i == 0 or pats[i - 1] != c):
                ax.text(i + 0.3, 0.5, f"{c}개", va="center", fontsize=8.5, color="white" if c in (1, 3) else NAVY, weight="bold")
        for s in (0, 15):
            ax.add_patch(plt.Rectangle((s, -0.42 if s else -0.22), 30, 0.12, color=NAVY if s == 0 else MUTED, lw=0))
        ax.set_xlim(0, 53)
        ax.set_ylim(-0.5, 1)
        ax.set_yticks([])
        ax.set_title(title, fontsize=10, loc="left", color=NAVY, weight="bold", pad=3)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[-1].set_xlabel("프레임 (약 15fps)   ·   아래 막대: 학습 구간 1(0–29) / 구간 2(15–44)   ·   흰 칸: 규칙이 판정 보류", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "count_strip.png", bbox_inches="tight")
    plt.close(fig)


def frame_grid():
    import cv2

    tiles = []
    for lab in ORDER:
        row = []
        for k in range(5):
            idx = {"KICK": 1, "SNARE": 2, "CYMBAL": 3}[lab] + 3 * k
            im = cv2.imread(str(ROOT / "report_frames" / f"{lab}_{idx:02d}.jpg"))
            im = cv2.resize(im, (320, 240))
            cv2.rectangle(im, (0, 0), (319, 239), (255, 255, 255), 6)
            row.append(im)
        tiles.append(np.hstack(row))
    cv2.imwrite(str(OUT / "frame_grid.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
    test = []
    for idx, lab in ((31, "KICK"), (35, "SNARE"), (39, "CYMBAL")):
        im = cv2.resize(cv2.imread(str(ROOT / "report_frames" / f"{lab}_{idx}.jpg")), (320, 240))
        cv2.rectangle(im, (0, 0), (319, 239), (255, 255, 255), 6)
        test.append(im)
    cv2.imwrite(str(OUT / "test_grid.jpg"), np.hstack(test), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cv_conditions()
    cv_confusion()
    confidence()
    count_strip()
    frame_grid()
    print("저장:", OUT)


if __name__ == "__main__":
    main()
