import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.ticker import FuncFormatter

# ── 全局样式（深色科技风）────────────────────────────────────────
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

# ── 配色 ─────────────────────────────────────────────────────────
C_UNALIGNED = "#ff6b6b"
C_ALIGNED   = "#4fc3f7"
C_UNALIGNED_GLOW = "#ff6b6b55"
C_ALIGNED_GLOW   = "#4fc3f755"

def plot_memory_alignment(csv_file: str = "benchmark_memory_headdim.csv",
                          output_img: str = "benchmark_memory_headdim_plot.png"):
    try:
        df = pd.read_csv(csv_file)
    except FileNotFoundError:
        print("❌ 找不到 CSV 文件。")
        return

    df["Time_ms"] = pd.to_numeric(df["Time_ms"], errors="coerce")
    df = df.dropna(subset=["Time_ms"])

    tiers = df["Tier"].unique()
    aligned_data   = df[df["Type"] == "aligned"].set_index("Tier")["Time_ms"]
    unaligned_data = df[df["Type"] == "unaligned"].set_index("Tier")["Time_ms"]

    x = np.arange(len(tiers))
    width = 0.32

    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    fig.patch.set_alpha(1)

    # 横向网格
    ax.yaxis.grid(True, color="#21262d", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    # ── 柱状图（光晕 + 主体）─────────────────────────────────────
    def draw_bars(positions, values, color, glow_color):
        # 光晕层
        ax.bar(positions, values, width + 0.06,
               color=glow_color, zorder=1, linewidth=0)
        # 主体
        bars = ax.bar(positions, values, width,
                      color=color, zorder=2,
                      linewidth=0, alpha=0.92)
        # 顶部高亮线
        for bar in bars:
            bx = bar.get_x()
            bw = bar.get_width()
            bh = bar.get_height()
            ax.plot([bx + 0.02, bx + bw - 0.02], [bh, bh],
                    color="white", linewidth=1.2, alpha=0.4, zorder=3)
        return bars

    bars1 = draw_bars(x - width/2 - 0.02, unaligned_data[tiers], C_UNALIGNED, C_UNALIGNED_GLOW)
    bars2 = draw_bars(x + width/2 + 0.02, aligned_data[tiers],   C_ALIGNED,   C_ALIGNED_GLOW)

    # ── 数值标注 ─────────────────────────────────────────────────
    def autolabel(bars, color):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color=color,
                path_effects=[pe.withStroke(linewidth=2.5, foreground="#0d1117")],
            )

    autolabel(bars1, C_UNALIGNED)
    autolabel(bars2, C_ALIGNED)

    # ── 标题区 ───────────────────────────────────────────────────
    fig.text(0.055, 0.96,
             "Memory Alignment Impact  ·  Head Dimension Benchmark",
             fontsize=16, fontweight="bold", color="#e6edf3", va="top", ha="left")
    fig.text(0.055, 0.915,
             "Simulating 24-Layer Network (lower is better)",
             fontsize=12, color="#8b949e", va="top", ha="left")
    fig.add_artist(plt.Line2D([0.055, 0.945], [0.888, 0.888],
                              transform=fig.transFigure,
                              color="#21262d", linewidth=0.8))

    # ── 坐标轴 ───────────────────────────────────────────────────
    ax.set_ylabel("Computation Time  (ms)", fontsize=10, labelpad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(tiers, fontsize=10)
    ax.tick_params(axis="both", which="both", length=0, labelsize=9)

    # ── 图例 ─────────────────────────────────────────────────────
    import matplotlib.patches as mpatches
    handles = [
        mpatches.Patch(color=C_UNALIGNED, label="Unaligned  (e.g., Head_Dim = 63)"),
        mpatches.Patch(color=C_ALIGNED,   label="Aligned ×2  (e.g., Head_Dim = 64)"),
    ]
    legend = ax.legend(handles=handles, loc="upper left",
                       frameon=True, framealpha=0.15,
                       edgecolor="#30363d", facecolor="#161b22",
                       fontsize=9, handlelength=1.2, borderpad=0.8)
    for text in legend.get_texts():
        text.set_color("#e6edf3")

    # ── 保存 ─────────────────────────────────────────────────────
    plt.subplots_adjust(left=0.09, right=0.96, top=0.84, bottom=0.12)
    plt.savefig(output_img, dpi=300, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"📊 图表已保存为: {output_img}")
    plt.show()


if __name__ == "__main__":
    plot_memory_alignment()