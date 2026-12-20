"""p3 세 실행의 검증 결과를 비교한다. 최종 테스트 결과는 --test-model로만 읽는다.

python scripts/compare_models.py
python scripts/compare_models.py --test-model mean
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "comparison"
MODELS = {"mlp": "Baseline MLP", "mean": "Mean MLP", "geom": "Distance MLP"}
NAVY, TEAL, MUTED, LINE, RED = "#112D4A", "#007F79", "#53697E", "#D8E4EC", "#BB482A"
ERROR_FIELDS = ["model", "source", "actual", "predicted", "confidence", "windows"]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name, fields, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        output = csv.DictWriter(f, fieldnames=fields)
        output.writeheader()
        output.writerows(rows)


def read_predictions(kind, split):
    """혼동 행렬과 정확도는 영상마다 한 표만 세고 CSV의 정답·예측으로 교차 검증한다."""
    directory = RESULTS / kind
    meta = json.loads((directory / f"{split}_summary.json").read_text(encoding="utf-8-sig"))
    rows = read_csv(directory / f"{split}_predictions.csv")
    labels = meta["labels"]
    names = sorted(labels, key=labels.get)
    matrix = np.zeros((len(names), len(names)), dtype=int)
    sources = {}
    for row in rows:
        src, actual, predicted = row["source"], row["actual"], row["predicted"]
        if src in sources or int(row["correct"]) != int(actual == predicted):
            raise ValueError(f"{src}의 예측 결과가 중복되었거나 정답 여부가 다릅니다.")
        matrix[labels[actual], labels[predicted]] += 1
        sources[src] = (actual, int(row["windows"]))
    if (
        meta["model"] != kind
        or meta["split"] != split
        or not rows
        or len(rows) != meta["videos"]
        or int(matrix.trace()) != meta["video_correct"]
        or sum(v[1] for v in sources.values()) != meta["windows"]
    ):
        raise ValueError(f"{kind}의 {split} 결과 파일들이 서로 일치하지 않습니다.")
    return meta, rows, sources, names, matrix


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, facecolor="white")
    plt.close(fig)


def plot_confusion(kind, split, names, cm, excluded):
    """각 행의 영상 수가 달라도 비교하도록 배경은 행 비율, 큰 숫자는 원본 수로 표시한다."""
    n = len(names)
    total = cm.sum(axis=1, keepdims=True)
    ratios = np.divide(cm, total, out=np.zeros_like(cm, dtype=float), where=total > 0)
    palette = LinearSegmentedColormap.from_list("teal_navy", ["#F0F6FA", "#81DBCD", TEAL, NAVY])
    fig, ax = plt.subplots(figsize=(6.6, 5.25))
    fig.subplots_adjust(left=0.23, right=0.95, top=0.73, bottom=0.10)
    title = "Validation" if split == "val" else "Test"
    fig.text(0.04, 0.91, f"{title}   /   {MODELS[kind]}", fontsize=19, weight="bold", color=NAVY)
    subtitle = f"{cm.trace()} of {cm.sum()} videos correct   •   {cm.trace() / cm.sum():.1%} accuracy"
    if split == "test":
        subtitle += f"   •   {len(excluded)} excluded"
    fig.text(0.04, 0.843, subtitle, fontsize=11.5, color=MUTED)
    ax.imshow(ratios, vmin=0, vmax=1, cmap=palette, aspect="auto")
    ax.set_xticks(range(n), names, fontsize=11)
    ax.set_yticks(range(n), [f"{label}\n(n={t})" for label, t in zip(names, total[:, 0])], fontsize=11)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=7, colors=NAVY)
    ax.spines[:].set_visible(False)
    for k in range(1, n):
        ax.axhline(k - 0.5, color="white", lw=3)
        ax.axvline(k - 0.5, color="white", lw=3)
    for i in range(n):
        for j in range(n):
            count, rate = cm[i, j], ratios[i, j]
            color = "white" if rate >= 0.64 else NAVY
            if i != j and count and rate < 0.33:
                color = RED
            ax.text(
                j,
                i - 0.085,
                str(count),
                va="center",
                ha="center",
                weight="bold",
                fontsize=22,
                color=color,
            )
            percent = f"{rate:.1%}" if total[i, 0] else "No data"
            ax.text(j, i + 0.19, percent, va="center", ha="center", color=color, fontsize=11)
    fig.text(
        0.04,
        0.035,
        "Rows: actual     Columns: predicted     Cells: count and row share",
        color=MUTED,
        size=10,
    )
    save(fig, f"val_confusion_{kind}.png" if split == "val" else "test_confusion.png")


def plot_curves(records):
    fig, axes = plt.subplots(3, 2, figsize=(11.6, 8.5), sharex="col")
    fig.subplots_adjust(left=0.077, right=0.975, bottom=0.095, top=0.82, hspace=0.43, wspace=0.18)
    fig.text(0.03, 0.925, "Training history", weight="bold", color=NAVY, fontsize=21)
    fig.text(
        0.03,
        0.866,
        "Each observation is a 30-frame window. The vertical line marks the saved epoch.",
        color=MUTED,
        fontsize=11.5,
    )
    legend = [
        Line2D([], [], color=NAVY, lw=2.5, label="Train"),
        Line2D([], [], color=TEAL, lw=2.5, ls="--", label="Validation"),
    ]
    fig.legend(
        handles=legend,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.982),
        frameon=False,
        ncol=2,
        fontsize=11,
    )
    max_loss = max(
        float(row[f"{split}_loss"])
        for _, history, _ in records
        for row in history
        for split in ("train", "val")
    )
    for i, (kind, history, best) in enumerate(records):
        x = [int(r["epoch"]) for r in history]
        for j, metric in enumerate(["loss", "window_accuracy"]):
            ax = axes[i, j]
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=LINE, lw=0.85)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=10)
            label = "Cross-entropy loss" if not j else "Accuracy"
            ax.set_title(
                f"{MODELS[kind]}   /   {label}",
                loc="left",
                pad=8,
                color=NAVY,
                fontsize=13,
                weight="bold",
            )
            ax.axvline(best, color="#92ABBE", ls=":", lw=1.5)
            for split, color, ls in [("train", NAVY, "-"), ("val", TEAL, "--")]:
                y = [float(r[f"{split}_{metric}"]) for r in history]
                ax.plot(x, y, color=color, ls=ls, lw=2.3)
                if split == "val":
                    ax.scatter(
                        [best], [y[x.index(best)]], color=TEAL, s=42, edgecolors="white", zorder=4
                    )
            ax.set_ylim(-0.015, 1.045 if j else max(0.05, max_loss * 1.05))
            if j:
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
            ax.set_xlim(min(x) - 0.35, max(x) + 0.35)
            if i == 2:
                ax.set_xlabel("Epoch", fontsize=10, color=MUTED)
    save(fig, "learning_curves.png")


def plot_table(records):
    fig = plt.figure(figsize=(10.8, 3.8))
    line = lambda y: fig.add_artist(Line2D([0.03, 0.97], [y, y], color=LINE, lw=1))

    def row(y, values, size, color, bold):
        for i, (x, val) in enumerate(zip([0.035, 0.32, 0.475, 0.645, 0.81, 0.95], values)):
            fig.text(
                x,
                y,
                str(val),
                ha="right" if i else "left",
                va="center",
                color=color,
                size=size,
                weight="bold" if bold else "normal",
            )

    fig.text(0.03, 0.83, "Validation by model", fontsize=21, weight="bold", color=NAVY)
    row(
        0.652,
        ["Model", "Input size", "Epoch", "Window acc.", "Correct", "Video acc."],
        11,
        MUTED,
        False,
    )
    for i, (r, y) in enumerate(zip(records, [0.507, 0.362, 0.217])):
        line(y + 0.072)
        row(
            y,
            [
                MODELS[r["model"]],
                f"{r['input_features']:,}",
                r["best_epoch"],
                f"{r['best_val_window_accuracy']:.1%}",
                f"{r['video_correct']}/{r['videos']}",
                f"{r['video_accuracy']:.1%}",
            ],
            14,
            [NAVY, TEAL, "#8D4918"][i],
            True,
        )
    line(0.151)
    fig.text(
        0.035,
        0.044,
        "The saved epoch maximizes validation window accuracy. Each video casts one vote.",
        color=MUTED,
        size=10,
    )
    save(fig, "validation.png")


def run(test_model=None):
    OUT.mkdir(exist_ok=True)
    curves, scores, panels = [], [], []
    expected = None
    for kind in MODELS:
        meta, rows, sources, names, matrix = read_predictions(kind, "val")
        history = read_csv(RESULTS / kind / "epochs.csv")
        best = meta["best_epoch"]
        if best not in [int(r["epoch"]) for r in history]:
            raise ValueError(f"{kind}의 에폭 기록을 확인하세요.")
        if expected is not None and sources != expected:
            raise ValueError(
                "세 모델에 사용한 검증 원본·정답·유효 구간 수가 다릅니다. 같은 분할을 사용하세요."
            )
        expected = sources
        curves.append((kind, history, best))
        keys = (
            "model",
            "input_features",
            "best_epoch",
            "best_val_window_accuracy",
            "video_correct",
            "videos",
            "video_accuracy",
            "windows",
            "train_windows",
            "run_id",
        )
        scores.append({k: meta[k] for k in keys})
        panels.append((kind, "val", meta, rows, names, matrix))
    if test_model:
        meta, rows, _, names, matrix = read_predictions(test_model, "test")
        if meta["run_id"] != next(r["run_id"] for r in scores if r["model"] == test_model):
            raise ValueError("검증 모델이 바뀌었습니다. 선택한 체크포인트로 p4를 다시 실행하세요.")
        panels.append((test_model, "test", meta, rows, names, matrix))
        write_csv("test_excluded.csv", ["source"], [{"source": p} for p in meta.get("excluded", [])])
    write_csv("validation.csv", list(scores[0]), scores)
    plot_table(scores)
    plot_curves(curves)
    errors = {"val": [], "test": []}
    for kind, split, meta, rows, names, matrix in panels:
        plot_confusion(kind, split, names, matrix, meta.get("excluded", []))
        for r in rows:
            if int(r["correct"]) == 0:
                errors[split].append({"model": kind, **{k: r[k] for k in ERROR_FIELDS[1:]}})
        print(
            f"{kind} {split}: {meta['video_correct']}/{meta['videos']} ({meta['video_accuracy']:.1%})"
        )
        if (matrix.sum(axis=1) == 0).any():
            print(
                "주의: 유효한 영상이 하나도 없는 클래스가 있습니다. 혼동 행렬과 제외 목록을 확인하세요."
            )
    for split in ["val", "test"] if test_model else ["val"]:
        failures = sorted(errors[split], key=lambda r: -float(r["confidence"]))
        write_csv(f"{split}_errors.csv", ERROR_FIELDS, failures)
    print("저장 위치:", OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-model", choices=MODELS, help="p4로 평가한 최종 모델만 지정합니다.")
    try:
        run(parser.parse_args().test_model)
    except FileNotFoundError as exc:
        raise SystemExit(f"결과 파일이 없습니다. p3와 필요한 p4를 먼저 실행하세요. {exc.filename}")
    except (ValueError, KeyError) as exc:
        raise SystemExit(f"실험 기록 오류: {exc}")
