import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# 设置全局字体大小
plt.rcParams.update({'font.size': 15})  # 设置全局字体大小

metrics = 'imagenetdogs'
x = [0, 0.05, 0.1, 0.2, 0.3, 0.4]
scan_sup = np.array([52.7,63.04,67.7,70.32,69.59,70.3])/100
Agent_scan_2b = np.array([52.7,65.16,67.71,69.04,69.94,69.9])/100

cdc_sup = np.array([79.4,79.568598,80.887607,81.942115,82.238646,82.91])/100
Agent_cdc_2b = np.array([79.4,78.203414,82.253006,82.347676,82.515794,82.45])/100

# metrics = 'cifar10'
# x = [0, 0.01, 0.02, 0.05,0.1, 0.2]
# scan_sup = np.array([71.2,72.58,75.78,78.0,80.71,83.59])/100
# Agent_scan_2b = np.array([71.2,72.43,74.97,76.9,77.99,81.8])/100
# Agent_scan_8b = np.array([71.2,73.3,74.98,77.78,80.21,83.15])/100
#
# cdc_sup = np.array([88.4,83.73,82.51,87.508514,90.812836,92.97094])/100
# Agent_cdc_2b = np.array([88.4,83.135372,84.040249,85.722246,87.850775,90.573979])/100
# Agent_cdc_8b = np.array([88.4,84.670486,82.732687,85.643703,89.065791,89.867673])/100

plt.figure(figsize=(7, 6))
# 绘图
# SCAN 家族 - 使用实线
plt.plot(range(len(x)), scan_sup, color='#08306b', label='SCAN_sup', linestyle='-', linewidth=2)
# plt.plot(range(len(x)), Agent_scan_8b, color='#2171b5', label='Agent_SCAN_8B', marker='o', markersize=4)
plt.plot(range(len(x)), Agent_scan_2b, color='#6baed6', label='Agent_SCAN_2B', marker='s', markersize=4)

# CDC 家族 - 使用实线
plt.plot(range(len(x)), cdc_sup, color='#7f0000', label='CDC_sup', linestyle='-', linewidth=2)
# plt.plot(range(len(x)), Agent_cdc_8b, color='#d7301f', label='Agent_CDC_8B', marker='^', markersize=4)
plt.plot(range(len(x)), Agent_cdc_2b, color='#fc8d59', label='Agent_CDC_2B', marker='v', markersize=4)

# 设置主要刻度
major_ticks = x  # 仅显示这些主要刻度
plt.gca().xaxis.set_major_locator(ticker.FixedLocator(major_ticks))
# 关闭次要刻度和次要网格线
plt.gca().xaxis.set_minor_locator(ticker.NullLocator())  # 不显示次要刻度
plt.grid(True, which='major', linestyle='--', linewidth=0.5)  # 仅显示主要网格线

# # 添加图例
plt.legend(ncol=2, loc='best', frameon=False)

# 添加标题和标签
plt.ylim(0.5, 1.0)
plt.xlabel(r"$\rho$")
x_major_locator = plt.MultipleLocator(0.2)
ax = plt.gca()
ax.xaxis.set_major_locator(x_major_locator)
plt.xticks(ticks=range(len(x)), labels=x)

plt.savefig(f"./nmi_{metrics}.pdf", bbox_inches='tight', pad_inches=0.1, dpi=300)
