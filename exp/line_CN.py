import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
import os

# 直接注册宋体风格字体文件（Noto Serif CJK SC Regular），绕过 conda 环境字体缓存问题
_FONT_PATH = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc'
fm.fontManager.addfont(_FONT_PATH)
_font_prop = fm.FontProperties(fname=_FONT_PATH)
_FONT_NAME = _font_prop.get_name()

plt.rcParams['font.family'] = _FONT_NAME
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({'font.size': 15})


def load_random_nmi(csv_path, ratios):
    if not os.path.exists(csv_path):
        return np.full(len(ratios), np.nan)
    df = pd.read_csv(csv_path)
    result = np.full(len(ratios), np.nan)
    for i, r in enumerate(ratios):
        row = df[np.isclose(df['qury_percentage'], r, atol=1e-6)]
        if not row.empty:
            result[i] = row.iloc[-1]['NMI']
    return result


def plot_dataset(x, scan_sup, Agent_scan, Random_scan,
                 cdc_sup, Agent_cdc, Random_cdc,
                 LLaVA_scan, LLaVA_cdc, name):
    fig, ax = plt.subplots(figsize=(9, 6))
    idx = list(range(len(x)))

    # SCAN 系列
    ax.plot(idx, scan_sup,    color='#08306b', label='SCAN（有监督）',          linestyle='-',  linewidth=2)
    ax.plot(idx, Agent_scan,  color='#6baed6', label='Agent_SCAN（Qwen）',      marker='s',     markersize=4)
    ax.plot(idx, Random_scan, color='#9ecae1', label='Agent_SCAN（随机采样）',  marker='s',     markersize=4,
            linestyle='--')
    ax.plot(idx, LLaVA_scan,  color='#2171b5', label='Agent_SCAN（LLaVA）',     marker='^',     markersize=4,
            linestyle='-.')

    # CDC 系列
    ax.plot(idx, cdc_sup,     color='#7f0000', label='CDC（有监督）',            linestyle='-',  linewidth=2)
    ax.plot(idx, Agent_cdc,   color='#fc8d59', label='Agent_CDC（Qwen）',        marker='v',     markersize=4)
    ax.plot(idx, Random_cdc,  color='#fdbb84', label='Agent_CDC（随机采样）',   marker='v',     markersize=4,
            linestyle='--')
    ax.plot(idx, LLaVA_cdc,   color='#d94801', label='Agent_CDC（LLaVA）',      marker='^',     markersize=4,
            linestyle='-.')

    ax.xaxis.set_major_locator(ticker.FixedLocator(idx))
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.grid(True, which='major', linestyle='--', linewidth=0.5)
    ax.legend(ncol=2, loc='best', frameon=False)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel(r"$\rho$")
    ax.set_xticks(idx)
    ax.set_xticklabels(x)

    out = f"./nmi_{name}_CN.pdf"
    fig.savefig(out, bbox_inches='tight', pad_inches=0.1, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


# ── imagenetdogs ──────────────────────────────────────────────────────────────
name_dogs = 'imagenetdogs'
x_dogs      = [0, 0.05, 0.1, 0.2, 0.3, 0.4]
ratios_dogs = [0.05, 0.1, 0.2, 0.3, 0.4]

scan_sup_dogs    = np.array([52.7, 63.0, 67.7, 70.3, 69.6, 70.3]) / 100
Agent_scan_dogs  = np.array([52.7, 65.2, 67.7, 69.0, 70.0, 69.9]) / 100
Random_scan_dogs = np.array([52.7, 63.4, 65.0, 68.6, 69.9, 70.1]) / 100
LLaVA_scan_dogs  = np.array([52.7, 58.5, 60.0, 64.5, 68.0, 68.6]) / 100

cdc_sup_dogs     = np.array([79.4, 79.6, 80.9, 81.9, 82.2, 82.9]) / 100
Agent_cdc_dogs   = np.array([79.4, 78.2, 82.3, 82.3, 82.5, 82.5]) / 100
Random_cdc_dogs  = np.array([79.4, 78.9, 78.3, 80.7, 82.1, 83.2]) / 100
LLaVA_cdc_dogs   = np.array([79.4, 73.6, 77.3, 83.2, 82.5, 83.1]) / 100

plot_dataset(x_dogs,
             scan_sup_dogs, Agent_scan_dogs, Random_scan_dogs,
             cdc_sup_dogs,  Agent_cdc_dogs,  Random_cdc_dogs,
             LLaVA_scan_dogs, LLaVA_cdc_dogs,
             name_dogs)

# ── cifar-10 ──────────────────────────────────────────────────────────────────
name_c10 = 'cifar10'
x_c10      = [0, 0.01, 0.02, 0.05, 0.1, 0.2]
ratios_c10 = [0.01, 0.02, 0.05, 0.1, 0.2]

scan_sup_c10     = np.array([71.2, 72.58, 75.78, 78.0,  80.71, 83.59]) / 100
Agent_scan_8b_c10 = np.array([71.2, 73.3,  74.98, 77.78, 80.21, 83.15]) / 100
Random_scan_c10  = np.array([71.2, 70.3, 70.9, 68.7, 67.6, 80.2]) / 100
LLaVA_scan_c10   = np.array([71.2, 72.36, 73.42, 75.06, 76.65, 77.78]) / 100

cdc_sup_c10      = np.array([88.4, 83.73, 82.51, 87.5, 90.8, 92.9 ]) / 100
Agent_cdc_8b_c10 = np.array([88.4, 84.670486, 82.732687, 85.643703, 89.065791, 89.867673]) / 100
Random_cdc_c10   = np.array([88.4, 80.0, 80.1, 83.5, 85.1, 86.8]) / 100
LLaVA_cdc_c10    = np.array([88.4, 84.0, 83.85, 88.19, 90.81, 92.17]) / 100

plot_dataset(x_c10,
             scan_sup_c10, Agent_scan_8b_c10, Random_scan_c10,
             cdc_sup_c10,  Agent_cdc_8b_c10,  Random_cdc_c10,
             LLaVA_scan_c10, LLaVA_cdc_c10,
             name_c10)
