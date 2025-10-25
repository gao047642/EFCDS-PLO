import os
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from sklearn.decomposition import PCA
from collections import defaultdict


def _load_templates_with_quality_check(template_dir, min_valid_samples, norm_lower_bound, norm_upper_bound):
    """带质量检查的模板加载"""
    templates = {}
    for file in os.listdir(template_dir):
        if file.endswith('.npy'):
            try:
                actor = os.path.splitext(file)[0]
                data = np.load(os.path.join(template_dir, file))

                # 质量过滤：去除异常特征
                norms = np.linalg.norm(data, axis=1)
                valid_mask = (norms > norm_lower_bound) & (norms < norm_upper_bound)
                filtered = data[valid_mask]

                if len(filtered) < min_valid_samples:
                    print(f"⚠️ 模板 {actor} 有效样本不足: {len(filtered)}")
                    continue

                templates[actor] = np.array(filtered)
                print(f"✅ 加载 {actor}: {len(filtered)}个样本 (原始{len(data)})")
            except Exception as e:
                print(f"加载模板 {file} 失败: {str(e)}")
    return templates


def _generate_clusters(templates, cluster_threshold, pca_components=50):
    all_data = []
    all_labels = []
    for actor, embeddings in templates.items():
        all_data.extend(embeddings)
        all_labels.extend([actor] * len(embeddings))

    all_data = np.array(all_data)

    # 添加PCA降维
    pca = PCA(n_components=pca_components)
    all_data_pca = pca.fit_transform(all_data)

    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric='cosine',
        linkage='average',
        distance_threshold=cluster_threshold
    ).fit(all_data_pca)

    return clustering.labels_, all_labels


def purity_score(y_true, y_pred):
    """计算纯度"""
    label_to_index = {label: index for index, label in enumerate(set(y_true))}
    num_true_labels = len(label_to_index)
    num_pred_labels = len(set(y_pred))

    contingency_matrix = np.zeros((num_true_labels, num_pred_labels))
    for i in range(len(y_true)):
        true_index = label_to_index[y_true[i]]
        pred_index = y_pred[i]
        contingency_matrix[true_index][pred_index] += 1
    return np.sum(np.amax(contingency_matrix, axis=0)) / np.sum(contingency_matrix)


if __name__ == "__main__":
    # 配置参数
    template_dir = r"F:\论文\my_sci\sci01\code\Step5_experiments\template_faces\faces600"
    min_valid_samples = 25
    norm_lower_bound = 0.5
    norm_upper_bound = 1.5

    # 加载模板
    templates = _load_templates_with_quality_check(template_dir, min_valid_samples, norm_lower_bound, norm_upper_bound)

    # 试验不同聚类阈值
    thresholds = [0.66,0.68,0.70,0.72,0.74,0.76,0.8,0.85]
    pca_components_list = [50, 128, 256]  # 新增不同的PCA维度

    for pca_components in pca_components_list:
        print(f"\n📊 PCA 维度为 {pca_components} 的聚类评估结果：")
        print(f"{'阈值':<10} {'类别数':<10} {'NMI':<10} {'ARI':<10} {'Purity':<10}")
        print("-" * 50)

        for threshold in thresholds:
            cluster_labels, true_labels = _generate_clusters(templates, threshold, pca_components)
            nmi = normalized_mutual_info_score(true_labels, cluster_labels)
            ari = adjusted_rand_score(true_labels, cluster_labels)
            purity = purity_score(true_labels, cluster_labels.tolist())
            num_clusters = len(set(cluster_labels))

            print(f"{threshold:<10.2f} {num_clusters:<10} {nmi:<10.4f} {ari:<10.4f} {purity:<10.4f}")