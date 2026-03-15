import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def plot_overhead():
    csv_file = "benchmark_memory_headdim.csv"
    try:
        df = pd.read_csv(csv_file)
    except FileNotFoundError:
        return

    df['Time_ms'] = pd.to_numeric(df['Time_ms'], errors='coerce')
    df = df.dropna(subset=['Time_ms'])
    
    tiers = df['Tier'].unique()
    aligned_data = df[df['Type'] == 'aligned'].set_index('Tier')['Time_ms']
    unaligned_data = df[df['Type'] == 'unaligned'].set_index('Tier')['Time_ms']

    # 计算额外开销的百分比: (Unaligned - Aligned) / Aligned * 100
    overhead_pct = ((unaligned_data - aligned_data) / aligned_data) * 100

    x = np.arange(len(tiers))
    width = 0.5
    
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    
    # 只画一根表示“多花了多少时间”的柱子
    bars = ax.bar(x, overhead_pct[tiers], width, color='#FF6347', edgecolor='black')

    ax.set_ylabel('Performance Penalty Overhead (%)', fontsize=12, fontweight='bold')
    ax.set_title('The Cost of Unaligned Memory\n(Percentage Slowdown vs Aligned Baseline)', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(tiers, fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # 动态设置 Y 轴顶部空间
    ax.set_ylim(0, overhead_pct.max() * 1.3)

    # 标上百分比
    for rect in bars:
        height = rect.get_height()
        ax.annotate(f'+{height:.2f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), 
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold', color='red')

    fig.tight_layout()
    plt.savefig("benchmark_memory_overhead_plot.png")
    print("📊 性能惩罚百分比图表已生成！")

if __name__ == "__main__":
    plot_overhead()