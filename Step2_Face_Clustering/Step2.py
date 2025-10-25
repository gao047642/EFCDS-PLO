from sklearn.cluster import KMeans
import os
import numpy as np
import math as m
import evaluate as eval
from SNN_Matrix import snn_sim_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA
import pandas as pd
from sklearn.metrics import adjusted_rand_score, confusion_matrix, normalized_mutual_info_score
import time
from sklearn.neighbors import kneighbors_graph

def calculate_purity(labels_true, labels_pred):
    cm = confusion_matrix(labels_true, labels_pred)
    return np.sum(np.amax(cm, axis=0)) / np.sum(cm)

def calculate_nmi(labels_true, labels_pred):
    return normalized_mutual_info_score(labels_true, labels_pred)

def calculate_ari(labels_true, labels_pred):
    return adjusted_rand_score(labels_true, labels_pred)

def getQ(data):
    '''获得约束矩阵'''
    data_length = len(data)
    k_clusters = []
    for i in range(data_length):
        if data[i][2] not in k_clusters:
            k_clusters.append(data[i][2])

def getW(data, k):
    """利用KNN获得相似矩阵"""
    # dis_matrix = similarity_matrix()
    # dis_matrix = rbf_similarity_matrix()
    dis_matrix = knn_similarity_matrix(data)
    W = np.zeros((len(data), len(data)))
    for idx, each in enumerate(dis_matrix):
        index_array = np.argsort(each)
        W[idx][index_array[1:k+1]] = 1
    tmp_W = np.transpose(W)
    W = (tmp_W+W)/2
    return W

def getD(W):
    """获得度矩阵"""
    D = np.diag(sum(W))
    return D

def getL(D, W):
    """获得拉普拉斯举着"""
    return D - W

def getEigen(L):
    """从拉普拉斯矩阵获得特征矩阵"""
    eigval, eigvec = np.linalg.eig(L)
    ix = np.argsort(eigval)[0:cluster_num]
    return eigvec[:, ix]

def loadMyData():
    dimension = 128
    data_path = r'F:\论文\my_sci\sci01\code\Step1_Face_Feature_Extraction\resnet_features.csv'
    df = pd.read_csv(data_path)
    features = df.loc[:, df.columns.str.startswith('feat_')].values # 提取特征列（假设以 'feat_' 开头）
    labels = df['label'].values # 提取标签列
    # print("标签示例（前5个）:", labels[:5])
    print("不同人脸标签（前6个）:", np.unique(labels)[:len(np.unique(labels))])
    print("标签类型:", type(labels[0]))
    print("类别数:", len(np.unique(labels)))
    label_encoder = LabelEncoder() # 将字符串标签编码为整数（如 'person1' → 0）
    labels_encoded = label_encoder.fit_transform(labels)
    pca = PCA(n_components=dimension, random_state=42)    # 使用 PCA 将特征降维到 256 维（你可以调整）
    features_pca = pca.fit_transform(features)
    print("PCA解释方差比例:", np.sum(pca.explained_variance_ratio_))  # 应>0.8
    cluster_num = len(np.unique(labels_encoded)) # 设置聚类数 = 类别数
    face_num = 0  # 全部作为无标签样本
    Mat_label = np.zeros((face_num, dimension), np.float32)
    Mat_Unlabel = features_pca
    labels_true = labels_encoded
    return cluster_num, Mat_label, Mat_Unlabel, labels_true

def rbf_similarity_matrix():
    """
    使用 RBF（高斯核）函数计算相似度矩阵，不依赖 SNN。
    """
    num_samples = MatX.shape[0]
    affinity_matrix = np.zeros((num_samples, num_samples), np.float32)
    sigma = 0.75  # 你可以尝试不同 sigma，比如 0.6~1.0
    for i in range(num_samples):
        for j in range(i + 1, num_samples):
            squared_dist = np.power(MatX[i] - MatX[j], 2).sum()
            rbf_value = np.exp(-squared_dist / (2 * sigma ** 2))
            affinity_matrix[i][j] = affinity_matrix[j][i] = rbf_value
    return affinity_matrix

def knn_similarity_matrix(data, n_neighbors=10):
    """
    使用 sklearn 的 kneighbors_graph 构造 KNN 相似度矩阵（对称）。
    返回值为 numpy 数组类型矩阵。
    """
    knn_graph = kneighbors_graph(data, n_neighbors=n_neighbors, include_self=False, mode='connectivity')
    adjacency_matrix = knn_graph.toarray()
    # 构造对称矩阵 W = (W + W.T) / 2
    symmetric_matrix = (adjacency_matrix + adjacency_matrix.T) / 2
    return symmetric_matrix

def similarity_matrix():
    num_samples = MatX.shape[0]
    affinity_matrix = np.zeros((num_samples, num_samples), np.float32)
    affinity_snn_matrix = snn_sim_matrix(MatX)  # 根据SNN算法得到similarity矩阵，用于LPA传播
    sigma = 0.75
    max_snn_threshold = 5
    min_factor = 1.00
    max_factor = 1.12
    for i in range(num_samples):
        for j in range(i + 1, num_samples):
            squared_dist = np.power(MatX[i] - MatX[j], 2).sum()
            rbf_value = np.exp(-squared_dist / (2 * sigma ** 2))
            snn_value = affinity_snn_matrix[i][j]
            clipped_snn = min(snn_value, max_snn_threshold)
            snn_factor = min_factor + (clipped_snn / max_snn_threshold) * (max_factor - min_factor)
            affinity = rbf_value * snn_factor
            affinity_matrix[i][j] = affinity_matrix[j][i] = min(affinity, 1.0)
    # 根据成对约束 调整相似矩阵 modify similarity matrix according to the result in LPA
    # affinity_matrix = modify_affinity_matrix(affinity_matrix=affinity_matrix)
    return affinity_matrix

def similarity_matrix_by_distance():
    num_samples = MatX.shape[0]  # 802
    affinity_matrix = np.zeros((num_samples, num_samples), np.float32)
    for i in range(num_samples):
        for j in range(i+1,num_samples):
            affinity_matrix[i][j] = m.sqrt(np.power(MatX[i] - MatX[j], 2).sum())
    return affinity_matrix

if __name__ == "__main__":
    start_time = time.time()  # 开始计时
    cluster_num, Mat_label, Mat_Unlabel, true_predict_label = loadMyData()
    KNN_k = 5
    # 实现数组垂直合并
    MatX = np.vstack((Mat_label, Mat_Unlabel))
    num_label_samples = Mat_label.shape[0]  # 14
    # rbf_sigma = 0.075
    W = getW(MatX, KNN_k)
    D = getD(W)
    L = getL(D, W)  # 拉普拉斯矩阵
    eigvec = getEigen(L)  # 拉普拉斯矩阵特征分解
    clf = KMeans(n_clusters=cluster_num)
    s = clf.fit(np.real(eigvec))    # 使用np.real()处理eigvec 消除 复数。 否则会报错
    C = s.labels_
    # 创建包含真实标签和预测标签的DataFrame
    results_df = pd.DataFrame({
        'true_label': true_predict_label,  # 真实标签（整数编码后）
        'predicted_label': C  # 预测标签
    })
    # 添加原始字符串标签（如果需要）
    df = pd.read_csv(r'F:\论文\my_sci\sci01\code\Step1_Face_Feature_Extraction\resnet_features.csv')
    results_df['true_label_name'] = df['label']  # 原始字符串标签

    # 保存到CSV文件
    output_path = 'clustering_results.csv'
    results_df.to_csv(output_path, index=False)
    print(f"\n结果已保存到: {output_path}")
    if not os.path.exists('spectral_predict_labels.txt'):
        np.savetxt('spectral_predict_labels.txt', C)
    # 在调用 eva() 前打印标签信息
    print("\n===== 标签检查 =====")
    print("真实标签的类别编号:", np.unique(true_predict_label))
    print("预测标签的类别编号:", np.unique(C))
    print("真实标签总数:", len(np.unique(true_predict_label)))
    print("预测标签总数:", len(np.unique(C)))

    # 如果需要更详细的分布统计（每个类别/簇的样本数）
    print("\n真实标签分布:")
    for label in np.unique(true_predict_label):
        print(f"类别 {label}: {np.sum(true_predict_label == label)} 个样本")

    print("\n预测标签分布:")
    for cluster in np.unique(C):
        print(f"簇 {cluster}: {np.sum(C == cluster)} 个样本")

    # nmi, ari, purity = eval.eva(C, true_predict_label)
    # print("nmi = ",nmi)
    # print("ari = ", ari)
    # print("purity = ", purity)
    nmi = calculate_nmi(true_predict_label, C)
    purity = calculate_purity(true_predict_label, C)
    ari = calculate_ari(true_predict_label, C)
    print(f"NMI = {nmi:.4f}")
    print(f"Purity = {purity:.4f}")
    print(f"ARI = {ari:.4f}")
    end_time = time.time()  # 结束计时
    elapsed_time = end_time - start_time
    print(f"\n程序总运行时间：{elapsed_time:.2f} 秒")

'''
KMeans:                  Purity=0.4185, NMI=0.1712, ARI=0.1357, Time=0.59 seconds
AgglomerativeClustering: Purity=0.4278, NMI=0.1846, ARI=0.1509, Time=2.52 seconds
DBSCAN:                  Purity=0.2416, NMI=0.0000, ARI=0.0000, Time=0.41 seconds
Birch:                   Purity=0.3913, NMI=0.1724, ARI=0.1283, Time=3.39 seconds
LPA:                     Purity=0.2449, NMI=0.0168, ARI=-0.002, Time=2.24 seconds
SpectralClustering:      Purity=0.4054, NMI=0.2174, ARI=0.1714, Time=30.31 seconds
'''