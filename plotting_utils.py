"""
Chart & Figure Rendering Utility (`matplotlib` primary, pure OpenCV `cv2` fallback).

Ensures all experiment plots (Exp 1, Exp 2, Exp 3, Exp 4) render cleanly both on the
RTX 3070 workstation (with `matplotlib`) and on minimal offline environments where
only `numpy` and `opencv-python` are installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np


_RGB_PALETTE: List[Tuple[int, int, int]] = [
    (31, 119, 180),   # Blue
    (214, 39, 40),    # Red
    (44, 160, 44),    # Green
    (255, 127, 14),   # Orange
    (148, 103, 189),  # Purple
    (23, 190, 207),   # Cyan
]


def _has_matplotlib() -> bool:
    try:
        import matplotlib  # noqa: F401
        return True
    except ImportError:
        return False


def _rgb_to_bgr(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (int(rgb[2]), int(rgb[1]), int(rgb[0]))


def save_line_chart(
    save_path: Path | str,
    series: Sequence[Dict[str, object]],
    title: str,
    xlabel: str,
    ylabel: str,
    hline: Optional[Tuple[float, str]] = None,
) -> Path:
    """
    Render a multi-series line chart to PNG.

    Each item in `series` is a dict:
        {"label": str, "x": Sequence[float], "y": Sequence[float], "color": Optional[(R,G,B)]}
    """
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if _has_matplotlib():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=180)
        for idx, s in enumerate(series):
            rgb = s.get("color") or _RGB_PALETTE[idx % len(_RGB_PALETTE)]
            col = tuple(c / 255.0 for c in rgb)  # type: ignore[union-attr]
            ax.plot(s["x"], s["y"], lw=2.1, color=col, label=str(s["label"]))
        if hline is not None:
            ax.axhline(hline[0], color="#666666", lw=1.2, ls="--", label=hline[1])
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best", fontsize=9)
        fig.tight_layout()
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        return out

    # Pure OpenCV high-resolution anti-aliased renderer
    W, H = 1280, 760
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    ml, mr, mt, mb = 115, 45, 75, 95
    pw, ph = W - ml - mr, H - mt - mb

    all_x = np.concatenate([np.asarray(s["x"], dtype=np.float64) for s in series if len(s["x"]) > 0])  # type: ignore[arg-type]
    all_y = np.concatenate([np.asarray(s["y"], dtype=np.float64) for s in series if len(s["y"]) > 0])  # type: ignore[arg-type]
    if hline is not None:
        all_y = np.append(all_y, float(hline[0]))

    xmin, xmax = float(np.min(all_x)), float(np.max(all_x))
    if xmax <= xmin:
        xmax = xmin + 1.0
    ymin = min(0.0, float(np.min(all_y)))
    ymax = float(np.max(all_y)) * 1.08
    if ymax <= ymin:
        ymax = ymin + 1.0

    def to_px(xv: float, yv: float) -> Tuple[int, int]:
        px = int(round(ml + (xv - xmin) / (xmax - xmin) * pw))
        py = int(round(mt + ph - (yv - ymin) / (ymax - ymin) * ph))
        return px, py

    # Grid & ticks
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i in range(6):
        yv = ymin + (ymax - ymin) * (i / 5.0)
        _, py = to_px(xmin, yv)
        cv2.line(img, (ml, py), (ml + pw, py), (230, 230, 230), 1, cv2.LINE_AA)
        lbl = f"{yv:.2f}" if (ymax - ymin) < 10 else f"{yv:.1f}"
        cv2.putText(img, lbl, (18, py + 5), font, 0.48, (70, 70, 70), 1, cv2.LINE_AA)

        xv = xmin + (xmax - xmin) * (i / 5.0)
        px, _ = to_px(xv, ymin)
        cv2.line(img, (px, mt), (px, mt + ph), (230, 230, 230), 1, cv2.LINE_AA)
        xlbl = f"{xv:.2f}" if (xmax - xmin) < 20 else f"{xv:.0f}"
        cv2.putText(img, xlbl, (px - 18, mt + ph + 28), font, 0.48, (70, 70, 70), 1, cv2.LINE_AA)

    cv2.rectangle(img, (ml, mt), (ml + pw, mt + ph), (60, 60, 60), 2)

    if hline is not None:
        _, hy = to_px(xmin, float(hline[0]))
        for gx in range(ml, ml + pw, 16):
            cv2.line(img, (gx, hy), (min(gx + 9, ml + pw), hy), (110, 110, 110), 2, cv2.LINE_AA)

    # Plot curves
    for idx, s in enumerate(series):
        rgb = s.get("color") or _RGB_PALETTE[idx % len(_RGB_PALETTE)]
        bgr = _rgb_to_bgr(rgb)  # type: ignore[arg-type]
        xs = np.asarray(s["x"], dtype=np.float64)
        ys = np.asarray(s["y"], dtype=np.float64)
        pts = np.array([to_px(float(x), float(y)) for x, y in zip(xs, ys)], dtype=np.int32)
        if len(pts) >= 2:
            cv2.polylines(img, [pts], isClosed=False, color=bgr, thickness=3, lineType=cv2.LINE_AA)

    # Titles & axis labels
    cv2.putText(img, title, (ml, 42), font, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(img, xlabel, (ml + pw // 2 - 110, H - 22), font, 0.58, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(img, ylabel, (18, mt - 16), font, 0.52, (30, 30, 30), 1, cv2.LINE_AA)

    # Legend box
    lx, ly = ml + pw - 360, mt + 18
    n_leg = len(series) + (1 if hline is not None else 0)
    cv2.rectangle(img, (lx - 12, ly - 10), (ml + pw - 14, ly + 28 * n_leg + 6), (248, 248, 248), -1)
    cv2.rectangle(img, (lx - 12, ly - 10), (ml + pw - 14, ly + 28 * n_leg + 6), (180, 180, 180), 1)
    for idx, s in enumerate(series):
        rgb = s.get("color") or _RGB_PALETTE[idx % len(_RGB_PALETTE)]
        bgr = _rgb_to_bgr(rgb)  # type: ignore[arg-type]
        yy = ly + idx * 28 + 10
        cv2.line(img, (lx, yy), (lx + 28, yy), bgr, 3, cv2.LINE_AA)
        cv2.putText(img, str(s["label"]), (lx + 38, yy + 5), font, 0.48, (30, 30, 30), 1, cv2.LINE_AA)
    if hline is not None:
        yy = ly + len(series) * 28 + 10
        cv2.line(img, (lx, yy), (lx + 28, yy), (110, 110, 110), 2, cv2.LINE_AA)
        cv2.putText(img, hline[1], (lx + 38, yy + 5), font, 0.48, (60, 60, 60), 1, cv2.LINE_AA)

    cv2.imwrite(str(out), img)
    return out


def save_grouped_bar_chart(
    save_path: Path | str,
    categories: Sequence[str],
    groups: Sequence[Dict[str, object]],
    title: str,
    ylabel: str,
) -> Path:
    """
    Render a grouped bar chart with optional ±1 std error whiskers.

    Each item in `groups` is:
        {"label": str, "means": Sequence[float], "stds": Optional[Sequence[float]], "color": Optional[(R,G,B)]}
    """
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if _has_matplotlib():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9.0, 5.2), dpi=180)
        x = np.arange(len(categories), dtype=np.float64)
        n_grp = max(1, len(groups))
        width = 0.72 / n_grp
        for idx, g in enumerate(groups):
            rgb = g.get("color") or _RGB_PALETTE[idx % len(_RGB_PALETTE)]
            col = tuple(c / 255.0 for c in rgb)  # type: ignore[union-attr]
            means = [float(v) for v in g["means"]]  # type: ignore[union-attr]
            stds = [float(v) for v in g["stds"]] if g.get("stds") is not None else None  # type: ignore[union-attr]
            offset = (idx - 0.5 * (n_grp - 1)) * width
            bars = ax.bar(
                x + offset, means, width=width * 0.92, yerr=stds, capsize=4,
                color=col, alpha=0.88, label=str(g["label"])
            )
            for b, m in zip(bars, means):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    b.get_height(),
                    f"{m:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(categories)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="best", fontsize=9)
        fig.tight_layout()
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        return out

    # Pure OpenCV grouped bar chart renderer
    W, H = 1280, 760
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    ml, mr, mt, mb = 115, 45, 75, 95
    pw, ph = W - ml - mr, H - mt - mb
    font = cv2.FONT_HERSHEY_SIMPLEX

    max_val = 1e-6
    for g in groups:
        means = [float(v) for v in g["means"]]  # type: ignore[union-attr]
        stds = [float(v) for v in g["stds"]] if g.get("stds") is not None else [0.0] * len(means)  # type: ignore[union-attr]
        for m, s in zip(means, stds):
            max_val = max(max_val, m + s)
    ymax = max_val * 1.18

    for i in range(6):
        yv = ymax * (i / 5.0)
        py = int(round(mt + ph - (yv / ymax) * ph))
        cv2.line(img, (ml, py), (ml + pw, py), (230, 230, 230), 1, cv2.LINE_AA)
        lbl = f"{yv:.2f}" if ymax < 10 else f"{yv:.1f}"
        cv2.putText(img, lbl, (18, py + 5), font, 0.48, (70, 70, 70), 1, cv2.LINE_AA)

    cv2.rectangle(img, (ml, mt), (ml + pw, mt + ph), (60, 60, 60), 2)

    n_cat = max(1, len(categories))
    n_grp = max(1, len(groups))
    cat_slot = pw / n_cat
    bar_w = int(max(18, (cat_slot * 0.68) / n_grp))

    for c_idx, cat in enumerate(categories):
        cx = ml + int((c_idx + 0.5) * cat_slot)
        cv2.putText(
            img, str(cat), (cx - len(str(cat)) * 5, mt + ph + 34),
            font, 0.52, (30, 30, 30), 1, cv2.LINE_AA
        )
        for g_idx, g in enumerate(groups):
            rgb = g.get("color") or _RGB_PALETTE[g_idx % len(_RGB_PALETTE)]
            bgr = _rgb_to_bgr(rgb)  # type: ignore[arg-type]
            m = float(g["means"][c_idx])  # type: ignore[index]
            s = float(g["stds"][c_idx]) if g.get("stds") is not None else 0.0  # type: ignore[index]

            bx0 = int(round(cx + (g_idx - 0.5 * n_grp) * (bar_w + 6)))
            bx1 = bx0 + bar_w
            by1 = mt + ph
            by0 = int(round(mt + ph - (m / ymax) * ph))
            cv2.rectangle(img, (bx0, by0), (bx1, by1), bgr, -1)
            cv2.rectangle(img, (bx0, by0), (bx1, by1), (40, 40, 40), 1)

            if s > 0.0:
                mid_x = (bx0 + bx1) // 2
                ey_top = int(round(mt + ph - (min(ymax, m + s) / ymax) * ph))
                ey_bot = int(round(mt + ph - (max(0.0, m - s) / ymax) * ph))
                cv2.line(img, (mid_x, ey_top), (mid_x, ey_bot), (30, 30, 30), 2, cv2.LINE_AA)
                cv2.line(img, (mid_x - 6, ey_top), (mid_x + 6, ey_top), (30, 30, 30), 2, cv2.LINE_AA)
                cv2.line(img, (mid_x - 6, ey_bot), (mid_x + 6, ey_bot), (30, 30, 30), 2, cv2.LINE_AA)
                text_y = max(mt + 18, ey_top - 8)
            else:
                text_y = max(mt + 18, by0 - 8)

            val_txt = f"{m:.2f}"
            cv2.putText(img, val_txt, (bx0, text_y), font, 0.44, (20, 20, 20), 1, cv2.LINE_AA)

    cv2.putText(img, title, (ml, 42), font, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(img, ylabel, (18, mt - 16), font, 0.52, (30, 30, 30), 1, cv2.LINE_AA)

    lx, ly = ml + pw - 320, mt + 18
    cv2.rectangle(img, (lx - 12, ly - 10), (ml + pw - 14, ly + 28 * n_grp + 6), (248, 248, 248), -1)
    cv2.rectangle(img, (lx - 12, ly - 10), (ml + pw - 14, ly + 28 * n_grp + 6), (180, 180, 180), 1)
    for idx, g in enumerate(groups):
        rgb = g.get("color") or _RGB_PALETTE[idx % len(_RGB_PALETTE)]
        bgr = _rgb_to_bgr(rgb)  # type: ignore[arg-type]
        yy = ly + idx * 28 + 10
        cv2.rectangle(img, (lx, yy - 7), (lx + 24, yy + 7), bgr, -1)
        cv2.putText(img, str(g["label"]), (lx + 34, yy + 5), font, 0.48, (30, 30, 30), 1, cv2.LINE_AA)

    cv2.imwrite(str(out), img)
    return out
