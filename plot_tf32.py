import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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

C_OFF  = "#ff6b6b"   # TF32 OFF — 红
C_ON   = "#4fc3f7"   # TF32 ON  — 蓝
C_OFF_GLOW = "#ff6b6b55"
C_ON_GLOW  = "#4fc3f755"

def thousands(x, _):
    return f"{int(x):,}"

def draw_bars(ax, positions, values, color, glow_color, width):
    ax.bar(positions, values, width + 0.06, color=glow_color, zorder=1, linewidth=0)
    bars = ax.bar(positions, values, width, color=color, zorder=2, linewidth=0, alpha=0.92)
    for bar in bars:
        bx, bw, bh = bar.get_x(), bar.get_width(), bar.get_height()
        ax.plot([bx + 0.02, bx + bw - 0.02], [bh, bh],
                color="white", linewidth=1.2, alpha=0.4, zorder=3)
    return bars

def autolabel(ax, bars, color):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f"{h:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 5), textcoords="offset points",
            ha="center", va="bottom",
            fontsize=8.5, fontweight="bold", color=color,
            path_effects=[pe.withStroke(linewidth=2.5, foreground="#0d1117")],
        )

def plot_tf32_benchmark(csv_file: str = "benchmark_tf32.csv",
                        output_img: str = "benchmark_tf32_plot.png"):
    try:
        df = pd.read_csv(csv_file)
    except FileNotFoundError:
        print(f"❌ 找不到文件 {csv_file}，请先运行 benchmark.py 生成数据。")
        return

    df["Time_ms"] = pd.to_numeric(df["Time_ms"], errors="coerce")
    df = df.dropna(subset=["Time_ms"])

    seq_lens = sorted(df["Seq_Len"].unique())
    off_data = df[df["TF32_State"] == "OFF"].set_index("Seq_Len")["Time_ms"]
    on_data  = df[df["TF32_State"] == "ON"].set_index("Seq_Len")["Time_ms"]

    x = np.arange(len(seq_lens))
    width = 0.32

    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    fig.patch.set_alpha(1)

    ax.yaxis.grid(True, color="#21262d", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    bars_off = draw_bars(ax, x - width/2 - 0.02, off_data[seq_lens], C_OFF, C_OFF_GLOW, width)
    bars_on  = draw_bars(ax, x + width/2 + 0.02, on_data[seq_lens],  C_ON,  C_ON_GLOW,  width)

    autolabel(ax, bars_off, C_OFF)
    autolabel(ax, bars_on,  C_ON)

    # 加速比标注（ON/OFF 比值）
    for i, seq in enumerate(seq_lens):
        if seq in off_data and seq in on_data:
            ratio = off_data[seq] / on_data[seq]
            ax.text(x[i], max(off_data[seq], on_data[seq]) + ax.get_ylim()[1] * 0.04,
                    f"×{ratio:.1f}",
                    ha="center", va="bottom", fontsize=8, color="#ffd700", fontweight="bold",
                    path_effects=[pe.withStroke(linewidth=2, foreground="#0d1117")])

    # ── 标题区 ───────────────────────────────────────────────────
    fig.text(0.055, 0.96,
             "TF32 vs FP32  ·  Tensor Core Acceleration Benchmark",
             fontsize=16, fontweight="bold", color="#e6edf3", va="top", ha="left")
    fig.text(0.055, 0.915,
             "TF32 ON activates Tensor Cores  ·  lower is better  ·  ×N = speedup",
             fontsize=12, color="#8b949e", va="top", ha="left")
    fig.add_artist(plt.Line2D([0.055, 0.945], [0.888, 0.888],
                              transform=fig.transFigure,
                              color="#21262d", linewidth=0.8))

    # ── 坐标轴 ───────────────────────────────────────────────────
    ax.set_ylabel("Computation Time  (ms)", fontsize=10, labelpad=10)
    ax.set_xticks(x)
    ax.set_xticklabels([f"T = {thousands(s, None)}" for s in seq_lens], fontsize=10)
    ax.tick_params(axis="both", which="both", length=0, labelsize=9)

    # ── 图例 ─────────────────────────────────────────────────────
    handles = [
        mpatches.Patch(color=C_OFF, label="TF32 OFF  —  Pure FP32 (CUDA Cores)"),
        mpatches.Patch(color=C_ON,  label="TF32 ON   —  TF32 (Tensor Cores)"),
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
    plot_tf32_benchmark()