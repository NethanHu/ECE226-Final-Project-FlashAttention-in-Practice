import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.ticker import FuncFormatter

# ── 全局字体与样式 ────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "DejaVu Sans",
    "axes.facecolor":     "#0d1117",
    "figure.facecolor":   "#0d1117",
    "text.color":         "#e6edf3",
    "axes.labelcolor":    "#8b949e",
    "xtick.color":        "#8b949e",
    "ytick.color":        "#8b949e",
    "axes.edgecolor":     "#21262d",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.spines.left":   False,
    "axes.spines.bottom": False,
})

# ── 配色方案（Neon accent on dark） ───────────────────────────────
PALETTE = {
    "naive":    {"color": "#ff6b6b", "glow": "#ff000066", "label": "Naive"},
    "compiled": {"color": "#4fc3f7", "glow": "#00aaff66", "label": "torch.compile"},
    "triton":   {"color": "#69ff97", "glow": "#00ff6666", "label": "Triton"},
}

def thousands(x, _):
    return f"{int(x):,}"

def plot_benchmark(csv_file: str = "benchmark_results.csv",
                   output_img: str = "benchmark_plot.png"):
    # ── 读取数据 ──────────────────────────────────────────────────
    try:
        df = pd.read_csv(csv_file)
    except FileNotFoundError:
        print(f"❌ 找不到文件 {csv_file}，请先运行 benchmark.py 生成数据。")
        return

    df["Time_ms"] = pd.to_numeric(df["Time_ms"], errors="coerce")

    # ── 画布 ──────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=300)
    fig.patch.set_alpha(1)

    # 细网格线
    ax.yaxis.grid(True, color="#21262d", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    # ── 绘制每条曲线 ──────────────────────────────────────────────
    for model_name, style in PALETTE.items():
        sub = (df[df["Model"] == model_name]
               .sort_values("Seq_Len")
               .dropna(subset=["Time_ms"]))
        if sub.empty:
            continue

        x = sub["Seq_Len"].values
        y = sub["Time_ms"].values

        # 填充面积（半透明渐变感）
        ax.fill_between(x, y, alpha=0.08, color=style["color"], zorder=1)

        # 光晕效果（宽线 + 模糊色）
        ax.plot(x, y, color=style["glow"], linewidth=8, alpha=0.35,
                solid_capstyle="round", zorder=2)

        # 主线
        line, = ax.plot(x, y,
                        color=style["color"],
                        linewidth=2.2,
                        solid_capstyle="round",
                        zorder=3)

        # 数据点
        ax.scatter(x, y,
                   color=style["color"],
                   s=55, zorder=4,
                   edgecolors="#0d1117", linewidths=1.5)

        # 末端标签
        ax.annotate(
            style["label"],
            xy=(x[-1], y[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            fontsize=9.5,
            fontweight="bold",
            color=style["color"],
            va="center",
            path_effects=[pe.withStroke(linewidth=3, foreground="#0d1117")],
        )

    # ── 装饰性顶部标题栏 ──────────────────────────────────────────
    fig.text(0.055, 0.95,
             "ATTENTION FORWARD PASS  ·  PERFORMANCE BENCHMARK",
             fontsize=16, fontweight="bold", color="#e6edf3",
             va="top", ha="left")
    fig.text(0.055, 0.905,
             "Sequence length vs. computation time  —  lower is better",
             fontsize=12, color="#8b949e", va="top", ha="left")

    # 顶部细装饰线
    fig.add_artist(plt.Line2D([0.055, 0.945], [0.875, 0.875],
                              transform=fig.transFigure,
                              color="#21262d", linewidth=1))

    # ── 坐标轴格式 ────────────────────────────────────────────────
    ax.xaxis.set_major_formatter(FuncFormatter(thousands))
    ax.set_xlabel("Sequence Length  (T)", fontsize=10, labelpad=10)
    ax.set_ylabel("Computation Time  (ms)", fontsize=10, labelpad=10)
    ax.tick_params(axis="both", which="both", length=0, labelsize=9)

    # ── 图例 ──────────────────────────────────────────────────────
    handles = [
        mpatches.Patch(color=v["color"], label=v["label"])
        for v in PALETTE.values()
    ]
    legend = ax.legend(
        handles=handles,
        loc="upper left",
        frameon=True,
        framealpha=0.15,
        edgecolor="#30363d",
        facecolor="#161b22",
        fontsize=9.5,
        handlelength=1.2,
        handleheight=0.9,
        borderpad=0.8,
    )
    for text in legend.get_texts():
        text.set_color("#e6edf3")

    # ── 布局 & 保存 ───────────────────────────────────────────────
    plt.subplots_adjust(left=0.09, right=0.88, top=0.84, bottom=0.12)
    plt.savefig(output_img, dpi=300, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"📊 图表已保存为: {output_img}")
    plt.show()


if __name__ == "__main__":
    plot_benchmark()