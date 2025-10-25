import pandas as pd
import numpy as np
import time
from sklearn.cluster import KMeans, SpectralClustering, AgglomerativeClustering, DBSCAN, Birch
from sklearn.metrics import normalized_mutual_info_score as nmi_score
from sklearn.metrics import adjusted_rand_score as ari_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import kneighbors_graph
from collections import Counter
import networkx as nx
from networkx.algorithms import community

# ----------- 计算 Purity -----------
def purity_score(y_true, y_pred):
    contingency_matrix = {}
    for cluster in set(y_pred):
        indices = np.where(y_pred == cluster)[0]
        true_labels = y_true[indices]
        if len(true_labels) == 0:
            continue
        most_common_label_count = Counter(true_labels).most_common(1)[0][1]
        contingency_matrix[cluster] = most_common_label_count
    return sum(contingency_matrix.values()) / len(y_true)

# ----------- 读取 CSV 特征 -----------
csv_path = r'lfw_all_facenet_embeddings.csv'  # 你提取后保存的路径
df = pd.read_csv(csv_path)

# 提取特征和标签
features_full = df.loc[:, df.columns.str.startswith('feat_')].values

# 把 identity（人名）转换为数值标签
le = LabelEncoder()
labels = le.fit_transform(df['identity'])
n_clusters = len(np.unique(labels))

# PCA降维（加快聚类速度）
pca = PCA(n_components=256, random_state=42)
features = pca.fit_transform(features_full)

# ----------- 定义聚类模型 -----------
cluster_algorithms = {
    'KMeans': KMeans(n_clusters=n_clusters, random_state=42),
    'SpectralClustering': SpectralClustering(n_clusters=n_clusters, assign_labels='discretize', random_state=42, affinity='nearest_neighbors', n_neighbors=10),
    'AgglomerativeClustering': AgglomerativeClustering(n_clusters=n_clusters),
    'DBSCAN': DBSCAN(eps=3, min_samples=5),
    'Birch': Birch(n_clusters=n_clusters)
}

# ----------- 运行每个聚类算法并评估 -----------
for name, model in cluster_algorithms.items():
    print(f"\n▶ 正在运行 {name}...")
    start_time = time.time()

    if name == 'DBSCAN':
        y_pred = model.fit_predict(features)
        noise_points = (y_pred == -1)
        if noise_points.any():
            y_pred[noise_points] = max(y_pred) + 1
    else:
        y_pred = model.fit_predict(features)

    elapsed_time = time.time() - start_time

    pur = purity_score(labels, y_pred)
    nmi = nmi_score(labels, y_pred)
    ari = ari_score(labels, y_pred)

    print(f"{name}: Purity={pur:.4f}, NMI={nmi:.4f}, ARI={ari:.4f}, Time={elapsed_time:.2f} seconds")

# ----------- Label Propagation Algorithm (LPA) -----------
print(f"\n▶ 正在运行 LPA (Label Propagation)...")
start_time = time.time()

knn_graph = kneighbors_graph(features, n_neighbors=10, include_self=False)
G = nx.from_scipy_sparse_array(knn_graph)

communities = community.label_propagation_communities(G)
node_to_cluster = {}
for cluster_id, com in enumerate(communities):
    for node in com:
        node_to_cluster[node] = cluster_id

y_pred_lpa = np.array([node_to_cluster[i] for i in range(len(labels))])
elapsed_time = time.time() - start_time

pur = purity_score(labels, y_pred_lpa)
nmi = nmi_score(labels, y_pred_lpa)
ari = ari_score(labels, y_pred_lpa)

print(f"LPA: Purity={pur:.4f}, NMI={nmi:.4f}, ARI={ari:.4f}, Time={elapsed_time:.2f} seconds")
