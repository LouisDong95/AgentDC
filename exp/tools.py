import os
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

def tsne_plot(embeddings, labels, anchor_idx_list, query_idx, file_path='./'):
    n_clusters = len(np.unique(labels))
    tsne = TSNE(n_components=2, random_state=0, n_jobs=-1)
    X_2d = tsne.fit_transform(embeddings)

    plt.figure(figsize=(12, 12))

    # 修正：使用括号 () 调用颜色，tab10 或 tab20 适合离散类别
    cmap = plt.cm.get_cmap('tab10', n_clusters)

    # --- 2. 绘制每一类 ---
    for i in range(n_clusters):
        color = cmap(i)  # 获取当前类的颜色

        # A. 绘制背景点 (所属该类的所有点)
        mask = (labels == i)
        plt.scatter(X_2d[mask, 0], X_2d[mask, 1],
                    s=5, color=color, alpha=0.15, rasterized=True)

        # B. 绘制该类的 Query (叉号 'x')
        # 先找出属于当前类 i 的 query 索引
        current_query_mask = [q for q in query_idx if labels[q] == i]
        if len(current_query_mask) > 0:
            plt.scatter(X_2d[current_query_mask, 0], X_2d[current_query_mask, 1],
                        s=20, color=color, marker='x',
                        label=f'Query C{i}', alpha=0.9, linewidths=1.2)

        # C. 绘制该类的 Anchors (五角星 '*')
        # anchor_idx_list 假设是 [[class0_ids], [class1_ids], ...]
        if i < len(anchor_idx_list):
            current_anchors = anchor_idx_list[i]
            if len(current_anchors) > 0:
                plt.scatter(X_2d[current_anchors, 0], X_2d[current_anchors, 1],
                            s=20, color='black', marker='*', linewidths=1.5,
                            label=f'Anchor C{i}', zorder=10)

    # --- 3. 界面美化 ---
    ax = plt.gca()
    ax.axis('off')

    # 如果类别太多，图例可能会很乱，可以选一部分显示
    # plt.legend(loc='best', markerscale=0.6, ncol=2)

    plt.savefig(file_path, format='pdf', bbox_inches='tight', pad_inches=0.1, dpi=100)
    plt.close()