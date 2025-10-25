import math
import numpy as np
from scipy.special import comb
from scipy.optimize import linear_sum_assignment

def eva(A, B):
    total = len(A)
    A_ids = set(A)
    B_ids = set(B)
    MI = 0
    eps = 1.4e-45
    purity = 0

    # 计算ARI
    def adjusted_rand_index(A, B):
        # 创建列联表/混淆矩阵
        classes = np.unique(A)
        clusters = np.unique(B)
        contingency = np.zeros((len(classes), len(clusters)), dtype=int)

        for i, class_label in enumerate(classes):
            for j, cluster_label in enumerate(clusters):
                contingency[i, j] = np.sum((A == class_label) & (B == cluster_label))

        # 计算各种组合数
        sum_comb_c = sum(comb(n_c, 2) for n_c in np.sum(contingency, axis=1))
        sum_comb_k = sum(comb(n_k, 2) for n_k in np.sum(contingency, axis=0))
        sum_comb = sum(comb(n_ij, 2) for n_ij in contingency.flatten())
        total_comb = comb(len(A), 2)

        # 计算ARI
        expected_index = sum_comb_c * sum_comb_k / total_comb
        max_index = (sum_comb_c + sum_comb_k) / 2
        ari = (sum_comb - expected_index) / (max_index - expected_index)

        return ari

    ari = adjusted_rand_index(A, B)

    for idA in A_ids:
        max_purity = 0.0
        for idB in B_ids:
            idAOccur = np.where(A == idA)                     # 返回下标
            idBOccur = np.where(B == idB)
            idABOccur = np.intersect1d(idAOccur, idBOccur)
            px = 1.0*len(idAOccur[0])/total
            py = 1.0*len(idBOccur[0])/total
            pxy = 1.0*len(idABOccur)/total
            MI = MI + pxy*math.log(pxy/(px*py)+eps, 2)       # 互信息计算
            if len(idABOccur) > max_purity:                  # 纯度计算
                max_purity = len(idABOccur)
                purity = purity + 1.0*len(idABOccur)/total

    # 标准化互信息 3268238073
    Hx = 0
    for idA in A_ids:
        idAOccurCount = 1.0*len(np.where(A == idA)[0])
        Hx = Hx - (idAOccurCount/total)*math.log(idAOccurCount/total+eps, 2)
    Hy = 0
    for idB in B_ids:
        idBOccurCount = 1.0*len(np.where(B == idB)[0])
        Hy = Hy - (idBOccurCount/total)*math.log(idBOccurCount/total+eps, 2)
    NMI = 2.0*MI/(Hx+Hy)

    return NMI, ari, purity

