import matplotlib.pyplot as plt
import numpy as np

# 设置全局字体大小
plt.rcParams.update({'font.size': 15})  # 设置全局字体大小
# 1. 准备数据
data = 'acc_cifar10'
x_labels = [0.01, 0.02, 0.05, 0.1, 0.2] # 取前5个以匹配数据长度
SCAN = [0.32, 0.33, 0.37, 0.44, 0.52]
CDC = [0.44,0.48,0.56,0.68,0.81]
Agent_SCAN = [0.96, 0.94, 0.92, 0.95, 0.94]
Agent_CDC = [0.74,0.88,0.77,0.79,0.95]


# data = 'acc_imagenetdogs'
# x_labels = [0.05, 0.1, 0.2, 0.3, 0.4]
# SCAN = [0.23,0.23,0.25,0.26,0.28]
# CDC = [0.35,0.43,0.49,0.53,0.61]
# Agent_SCAN = [0.25,0.29,0.27,0.32,0.35]
# Agent_CDC = [0.48,0.52,0.43,0.58,0.71]


x = np.arange(len(x_labels))  # 柱状图的基准位置
width = 0.25  # 每个柱子的宽度

# 2. 创建画布
plt.figure(figsize=(7,5), dpi=120)

# 3. 绘制三组柱状图
# 使用了偏学术的配色方案
plt.bar(x - 1.5*width, SCAN, width, label='SCAN', color='#6baed6', edgecolor='black', linewidth=0.8)
plt.bar(x - 0.5*width, Agent_SCAN, width, label='Agent_SCAN', color='#2171b5', edgecolor='black', linewidth=0.8)
plt.bar(x + 0.5*width, CDC, width, label='CDC', color='#fc8d59', edgecolor='black', linewidth=0.8)
plt.bar(x + 1.5*width, Agent_CDC, width, label='Agent_CDC', color='#d7301f', edgecolor='black', linewidth=0.8)

# 4. 美化界面
plt.xlabel(r"$\rho$", fontsize=12)
# plt.ylabel('ACC', fontsize=12)

# 设置 x 轴刻度标签
plt.xticks(x, x_labels)

# 设置 y 轴范围（让图表看起来更舒展）
plt.ylim(0, 1.15)

# 添加网格线（只在 y 轴方向，增加可读性）
plt.grid(axis='y', linestyle='--', alpha=0.7)

# 添加图例
plt.legend(loc='upper left', frameon=True, fontsize=10)

# 5. 自动调整布局并保存
plt.tight_layout()
# 建议保存为 PDF 以便在 LaTeX 中使用，或者高分辨率 PNG
# plt.savefig('comparison_bar_chart.pdf', bbox_inches='tight')
plt.savefig(f"./{data}.pdf", bbox_inches='tight', pad_inches=0.1, dpi=300)
