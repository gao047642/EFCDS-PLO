import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN, KMeans, AgglomerativeClustering, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import NearestNeighbors
from collections import Counter
import hdbscan
import warnings
warnings.filterwarnings("ignore")

# 计算 purity
def purity_score(y_true, y_pred):
    contingency_matrix = {}
    for cluster in set(y_pred):
        indices = np.where(y_pred == cluster)[0]
        if cluster == -1:
            continue  # 忽略噪声
        true_labels = y_true[indices]
        if len(true_labels) == 0:
            continue
        most_common = Counter(true_labels).most_common(1)[0][1]
        contingency_matrix[cluster] = most_common
    return sum(contingency_matrix.values()) / len(y_true)

# 自动估计 DBSCAN 的 eps
def estimate_eps(X, k=5):
    neigh = NearestNeighbors(n_neighbors=k)
    distances, _ = neigh.fit(X).kneighbors(X)
    distances = np.sort(distances[:, -1])
    return np.percentile(distances, 90)

# 简化版 DPC（密度峰值聚类）
def dpc_cluster(X, percent=2.0):
    from sklearn.metrics import pairwise_distances
    D = pairwise_distances(X)
    N = D.shape[0]
    dc = np.percentile(D, percent)
    rho = np.sum(np.exp(-(D / dc) ** 2), axis=1) - 1  # 密度估计
    delta = np.zeros(N)
    nneigh = np.zeros(N, dtype=int)

    # 计算 delta 和最近高密度点
    for i in np.argsort(-rho):
        if i == np.argmax(rho):
            delta[i] = D[i].max()
            nneigh[i] = -1
        else:
            higher_density = np.where(rho > rho[i])[0]
            delta[i] = np.min(D[i, higher_density])
            nneigh[i] = higher_density[np.argmin(D[i, higher_density])]

    # 选择中心点：前 k 个 delta * rho 最大值（这里默认用真实簇数 6）
    score = rho * delta
    centers = np.argsort(-score)[:6]
    labels = -np.ones(N, dtype=int)
    for i, c in enumerate(centers):
        labels[c] = i
    # 传播标签
    for i in np.argsort(-rho):
        if labels[i] == -1:
            labels[i] = labels[nneigh[i]]
    return labels

# 主函数
def cluster_and_evaluate(csv_path):
    df = pd.read_csv(csv_path)
    features = df.iloc[:, 2:].values
    labels = LabelEncoder().fit_transform(df['label'].values)

    results = {}

    # 原始算法们
    eps = estimate_eps(features)
    results['DBSCAN'] = DBSCAN(eps=eps, min_samples=5).fit_predict(features)
    results['Agglomerative'] = AgglomerativeClustering(n_clusters=6, linkage='average').fit_predict(features)
    results['KMeans'] = KMeans(n_clusters=6, random_state=0).fit_predict(features)
    results['Spectral'] = SpectralClustering(n_clusters=6, affinity='nearest_neighbors', assign_labels='kmeans', random_state=0).fit_predict(features)

    # ✅ 新增：HDBSCAN
    results['HDBSCAN'] = hdbscan.HDBSCAN(min_cluster_size=10).fit_predict(features)

    # ✅ 新增：GMM
    gmm = GaussianMixture(n_components=6, random_state=0)
    results['GMM'] = gmm.fit(features).predict(features)

    # ✅ 新增：Density Peaks Clustering（DPC）
    results['DPC'] = dpc_cluster(features, percent=2.0)

    # 评估
    print(f"{'Algorithm':<15} {'Purity':>8} {'NMI':>8} {'ARI':>8}")
    print("=" * 45)
    for name, pred in results.items():
        purity = purity_score(labels, pred)
        nmi = normalized_mutual_info_score(labels, pred)
        ari = adjusted_rand_score(labels, pred)
        print(f"{name:<15} {purity:8.4f} {nmi:8.4f} {ari:8.4f}")

# 路径
csv_path = r'F:\论文\my_sci\sci01\code\Step5_experiments\faces\face5000_add_300\facenet_features.csv'
cluster_and_evaluate(csv_path)
