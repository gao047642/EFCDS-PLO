import os
import cv2
import numpy as np
import json
import time
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import precision_recall_curve, average_precision_score
from matplotlib import pyplot as plt
from face_annotation import RobustFaceTracker
from sklearn.preprocessing import normalize
from collections import defaultdict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


class NewFaceRecognitionEvaluator:
    def __init__(self, config):
        self.config = config
        self.classes = self._load_classes()
        self.gt_data = self._load_annotations()

        # 初始化跟踪器（带模板）
        self.tracker = RobustFaceTracker(
            template_dir=config["template_dir"],
            detection_threshold=config["detection_threshold"],
            min_track_length=config["min_track_length"],
            max_gap_frames=config["max_gap_frames"],
            cluster_threshold=config["cluster_threshold"],
            frame_conflict_penalty=config["frame_conflict_penalty"],
            min_valid_samples=config["min_valid_samples"],
            norm_lower_bound=config["norm_lower_bound"],
            norm_upper_bound=config["norm_upper_bound"],
            sharpness_threshold=config["sharpness_threshold"],
            min_face_size=config["min_face_size"],
            margin=config["margin"],
            sim_threshold=config["sim_threshold"],
            vote_threshold_ratio=config["vote_threshold_ratio"],
            merge_threshold_frames=config["merge_threshold_frames"]
        )

        # 用于存储模板特征（用于分类验证）
        self.template_features = self._load_template_features(config["template_dir"])
        self.frame_data = {}  # 存储每帧检测结果用于轨迹生成

        # 初始化KNN和SVM模型
        self.knn = KNeighborsClassifier(n_neighbors=5, weights="uniform", metric="cosine")
        self.svm = SVC(probability=True)
        self._train_models()

    def _load_template_features(self, template_dir):
        """加载模板特征用于分类验证"""
        features = {}
        for file in os.listdir(template_dir):
            if file.endswith('.npy'):
                name = os.path.splitext(file)[0]
                data = np.load(os.path.join(template_dir, file))

                # 添加高斯平滑处理
                kernel_size = (5, 5)  # 高斯核的大小
                sigma = 1.0  # 高斯核的标准差
                smoothed_data = []
                for feature in data:
                    # 将特征向量转换为图像形状（这里假设特征向量是一维的）
                    feature_img = feature.reshape(1, -1)
                    # 应用高斯平滑
                    smoothed_feature = cv2.GaussianBlur(feature_img, kernel_size, sigma)
                    smoothed_data.append(smoothed_feature.flatten())

                smoothed_data = np.array(smoothed_data)

                # 添加高斯噪声
                noise_mean = 0
                noise_std = 0.075  # 可以调整噪声的标准差来控制噪声的强度
                noise = np.random.normal(noise_mean, noise_std, smoothed_data.shape)
                noisy_data = smoothed_data + noise

                features[name] = normalize(noisy_data)
        return features

    def _load_classes(self):
        """加载类别文件"""
        classes_path = os.path.join(self.config["labels_dir"], "classes.txt")
        if not os.path.exists(classes_path):
            raise FileNotFoundError(f"Classes file not found at {classes_path}")

        with open(classes_path, 'r', encoding='utf-8') as f:
            classes = [line.strip() for line in f.readlines() if line.strip()]
        return classes

    def _load_annotations(self):
        """加载所有标注数据"""
        gt_data = {}
        valid_classes = set(self.classes)

        for label_file in os.listdir(self.config["labels_dir"]):
            if label_file.endswith('.txt') and label_file != 'classes.txt':
                img_name = label_file.replace('.txt', '.jpg')
                img_path = os.path.join(self.config["images_dir"], img_name)
                if not os.path.exists(img_path):
                    continue

                with open(os.path.join(self.config["labels_dir"], label_file), 'r', encoding='utf-8') as f:
                    lines = f.readlines()

                boxes = []
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        try:
                            class_id, x_center, y_center, width, height = map(float, parts)
                            class_id = int(class_id)
                            if 0 <= class_id < len(self.classes):
                                class_name = self.classes[class_id]
                                if class_name in valid_classes:
                                    boxes.append({
                                        'class_id': class_id,
                                        'bbox': [x_center, y_center, width, height],
                                        'class_name': class_name
                                    })
                        except (ValueError, IndexError) as e:
                            print(f"Error parsing line in {label_file}: {line.strip()} - {str(e)}")
                            continue

                if boxes:
                    gt_data[img_name] = boxes
        return gt_data

    def _convert_yolo_to_xyxy(self, yolo_box, img_width, img_height):
        """将YOLO格式转换为xyxy格式"""
        x_center, y_center, width, height = yolo_box
        x1 = (x_center - width / 2) * img_width
        y1 = (y_center - height / 2) * img_height
        x2 = (x_center + width / 2) * img_width
        y2 = (y_center + height / 2) * img_height
        return [x1, y1, x2, y2]

    def _calculate_iou(self, box1, box2):
        """计算两个框的IoU"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2

        # 计算交集区域
        x_min = max(x1_min, x2_min)
        y_min = max(y1_min, y2_min)
        x_max = min(x1_max, x2_max)
        y_max = min(y1_max, y2_max)

        if x_max <= x_min or y_max <= y_min:
            return 0.0

        intersection = (x_max - x_min) * (y_max - y_min)
        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)

        return intersection / (area1 + area2 - intersection)

    def _predict_face_class_template(self, embedding):
        """使用模板 + 相似度阈值预测人脸类别"""
        if not hasattr(self, 'template_features') or not self.template_features:
            return 'unknown', 0.0

        max_sim = -1
        best_class = 'unknown'

        for name, templates in self.template_features.items():
            sim = np.max(np.dot(templates, embedding))
            if sim > max_sim:
                max_sim = sim
                best_class = name

        if max_sim < self.config["sim_threshold"]:
            best_class = 'unknown'

        return best_class, max_sim

    def _predict_face_class_knn(self, embedding):
        """使用KNN预测人脸类别"""
        embedding = np.array(embedding).reshape(1, -1)
        class_name = self.knn.predict(embedding)[0]
        confidence = np.max(self.knn.predict_proba(embedding))
        return class_name, confidence

    def _predict_face_class_svm(self, embedding):
        """使用SVM预测人脸类别"""
        embedding = np.array(embedding).reshape(1, -1)
        class_name = self.svm.predict(embedding)[0]
        confidence = np.max(self.svm.predict_proba(embedding))
        return class_name, confidence

    def _train_models(self):
        """训练KNN和SVM模型"""
        X = []
        y = []
        for name, templates in self.template_features.items():
            for template in templates:
                X.append(template)
                y.append(name)
        X = np.array(X)
        y = np.array(y)

        self.knn.fit(X, y)
        self.svm.fit(X, y)

    def evaluate(self):
        """执行评估（支持轨迹跟踪）"""
        results_template = []
        results_knn = []
        results_svm = []
        total_time = 0
        iou_threshold = 0.5

        # 首先收集所有帧的检测结果
        for img_name, gt_boxes in tqdm(self.gt_data.items(), desc="Processing Frames"):
            img_path = os.path.join(self.config["images_dir"], img_name)
            # 使用cv2.imdecode读取中文路径图片
            try:
                with open(img_path, 'rb') as f:
                    img_array = np.asarray(bytearray(f.read()), dtype=np.uint8)
                    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            except Exception as e:
                print(f"无法加载图片: {img_path}, 错误信息: {str(e)}")
                continue

            if img is None:
                print(f"无法加载图片: {img_path}")
                continue

            h, w = img.shape[:2]
            frame_idx = len(self.frame_data)  # 使用顺序索引作为帧号

            # 转换GT框格式
            gt_boxes_xyxy = []
            for box in gt_boxes:
                xyxy = self._convert_yolo_to_xyxy(box['bbox'], w, h)
                gt_boxes_xyxy.append({
                    'bbox': xyxy,
                    'class_name': box['class_name']
                })

            # 模型推理
            start_time = time.time()
            pred_boxes, embeddings = self.tracker.extract_embeddings(img)
            inference_time = time.time() - start_time
            total_time += inference_time

            # 记录当前帧的匹配结果（用于基础评估）
            self._record_frame_results(results_template, img_name, pred_boxes, embeddings, gt_boxes_xyxy, iou_threshold,
                                       self._predict_face_class_template)
            self._record_frame_results(results_knn, img_name, pred_boxes, embeddings, gt_boxes_xyxy, iou_threshold,
                                       self._predict_face_class_knn)
            self._record_frame_results(results_svm, img_name, pred_boxes, embeddings, gt_boxes_xyxy, iou_threshold,
                                       self._predict_face_class_svm)

        # 计算指标
        metrics_template = self._calculate_metrics(results_template, total_time)
        metrics_knn = self._calculate_metrics(results_knn, total_time)
        metrics_svm = self._calculate_metrics(results_svm, total_time)

        self._save_results(metrics_template, pd.DataFrame(results_template), "template")
        self._save_results(metrics_knn, pd.DataFrame(results_knn), "knn")
        self._save_results(metrics_svm, pd.DataFrame(results_svm), "svm")

        self._plot_curves(pd.DataFrame(results_template), "template")
        self._plot_curves(pd.DataFrame(results_knn), "knn")
        self._plot_curves(pd.DataFrame(results_svm), "svm")

        return metrics_template, metrics_knn, metrics_svm

    def _record_frame_results(self, results, img_name, pred_boxes, embeddings, gt_boxes_xyxy, iou_threshold,
                              predict_func):
        """记录单帧的检测结果"""
        # 初始化匹配状态
        gt_matched = [False] * len(gt_boxes_xyxy)

        # 对所有预测框进行识别
        for i, (pred_box, emb) in enumerate(zip(pred_boxes, embeddings) if pred_boxes else []):
            best_iou = 0
            best_gt_idx = -1

            for j, gt_box in enumerate(gt_boxes_xyxy):
                iou = self._calculate_iou(pred_box, gt_box['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = j

            if best_gt_idx != -1:
                gt_matched[best_gt_idx] = True

            # 预测类别和置信度
            pred_class, confidence = predict_func(emb)

            gt_class = None
            if best_gt_idx != -1:
                gt_class = gt_boxes_xyxy[best_gt_idx]['class_name']

            # 检查分类是否正确
            is_correct = (pred_class == gt_class)

            results.append({
                'image': img_name,
                'gt_class': gt_class,
                'pred_class': pred_class,
                'iou': best_iou,
                'is_tp': is_correct,
                'confidence': confidence,
                'is_detected': True,
                'is_track': False  # 标记为非轨迹结果
            })

        # 记录未匹配的GT (FN)
        for j, matched in enumerate(gt_matched):
            if not matched:
                results.append({
                    'image': img_name,
                    'gt_class': gt_boxes_xyxy[j]['class_name'],
                    'pred_class': None,
                    'iou': 0,
                    'is_tp': False,
                    'confidence': 0,
                    'is_detected': False,
                    'is_track': False
                })

    def _calculate_metrics(self, results, total_time):
        """计算评估指标"""
        df = pd.DataFrame(results)
        fps = len(self.gt_data) / total_time if total_time > 0 else 0

        # 检测指标（不考虑分类）
        tp_det = len(df[(df['is_detected'] == True) & (df['is_track'] == False)])
        fp_det = len(df[(df['is_detected'] == True) & (df['gt_class'].isnull()) & (df['is_track'] == False)])
        fn_det = len(df[(df['is_detected'] == False) & (~df['gt_class'].isnull())])

        precision_det = tp_det / (tp_det + fp_det) if (tp_det + fp_det) > 0 else 0
        recall_det = tp_det / (tp_det + fn_det) if (tp_det + fn_det) > 0 else 0
        f1_det = 2 * (precision_det * recall_det) / (precision_det + recall_det) if (precision_det + recall_det) > 0 else 0

        # 识别指标（考虑分类）
        tp = len(df[(df['is_detected'] == True) & (df['is_track'] == False) & (df['is_tp'] == True)])
        fp = len(df[(df['is_detected'] == True) & (df['is_track'] == False) & (df['is_tp'] == False)])
        fn = len(df[(df['is_detected'] == False) & (~df['gt_class'].isnull())])

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        # 确保识别阶段的 TP + FP 小于等于检测阶段的 TP + FP
        assert tp + fp <= tp_det + fp_det, "识别阶段的 TP + FP 大于检测阶段的 TP + FP"

        # 标准mAP计算（按类别）
        aps = []
        class_stats = {}
        for class_name in self.classes:
            class_df = df[df['gt_class'] == class_name]
            if len(class_df) == 0:
                class_stats[class_name] = {'ap': 0, 'support': 0}
                continue

            # 正样本：分类正确且IoU>=阈值
            y_true = ((class_df['pred_class'] == class_name) & (class_df['iou'] >= 0.5)).astype(int).values
            y_scores = class_df['confidence'].values

            # 确保有正样本
            if sum(y_true) > 0:
                ap = average_precision_score(y_true, y_scores)
            else:
                ap = 0

            aps.append(ap)
            class_stats[class_name] = {
                'ap': ap,
                'support': len(class_df),
                'precision': len(class_df[class_df['is_tp'] == True]) / max(1, len(
                    class_df[class_df['pred_class'] == class_name])),
                'recall': len(class_df[class_df['is_tp'] == True]) / len(class_df)
            }

        mAP = np.mean(aps) if aps else 0

        metrics = {
            'Detection_Precision': precision_det,
            'Detection_Recall': recall_det,
            'Detection_F1': f1_det,
            'Recognition_Precision': precision,
            'Recognition_Recall': recall,
            'Recognition_F1': f1,
            'mAP': mAP,
            'FPS': fps,
            'TP_detection': tp_det,
            'FP_detection': fp_det,
            'FN_detection': fn_det,
            'TP_recognition': tp,
            'FP_recognition': fp,
            'FN_recognition': fn,
            'Class_Stats': class_stats
        }

        return metrics

    def _save_results(self, metrics, df, method):
        """保存结果到CSV"""
        output_dir = os.path.join(self.config["output_dir"], method)
        os.makedirs(output_dir, exist_ok=True)

        # 保存指标
        metrics_df = pd.DataFrame([metrics])
        metrics_df.to_csv(os.path.join(output_dir, 'metrics.csv'), index=False)

        # 保存详细结果
        df.to_csv(os.path.join(output_dir, 'detailed_results.csv'), index=False)

        # 保存类别统计
        class_stats_df = pd.DataFrame(metrics['Class_Stats']).T
        class_stats_df.to_csv(os.path.join(output_dir, 'class_stats.csv'))

    def _plot_curves(self, df, method):
        """绘制曲线图"""
        output_dir = os.path.join(self.config["output_dir"], method)
        os.makedirs(output_dir, exist_ok=True)

        # Precision-Recall曲线（检测）
        if not df.empty:
            detected_df = df[df['is_detected'] == True]
            if not detected_df.empty:
                precision, recall, _ = precision_recall_curve(
                    (detected_df['iou'] >= 0.5).astype(int),
                    detected_df['iou']
                )
                plt.figure()
                plt.plot(recall, precision, marker='.')
                plt.xlabel('Recall')
                plt.ylabel('Precision')
                plt.title(f'{method} Detection Precision-Recall Curve')
                plt.savefig(os.path.join(output_dir, 'det_pr_curve.jpg'))
                plt.close()

        # Precision-Recall曲线（识别）
        if not df.empty:
            recognized_df = df[(df['is_detected'] == True) & (~df['gt_class'].isnull())]
            if not recognized_df.empty:
                y_true = (recognized_df['pred_class'] == recognized_df['gt_class']).astype(int)
                y_scores = recognized_df['confidence']

                if sum(y_true) > 0:
                    precision, recall, _ = precision_recall_curve(y_true, y_scores)
                    plt.figure()
                    plt.plot(recall, precision, marker='.')
                    plt.xlabel('Recall')
                    plt.ylabel('Precision')
                    plt.title(f'{method} Recognition Precision-Recall Curve')
                    plt.savefig(os.path.join(output_dir, 'rec_pr_curve.jpg'))
                    plt.close()


if __name__ == "__main__":
    # 配置参数 - 移除了PCA相关参数
    config = {
        "template_dir": r"F:\论文\my_sci\sci01\code\Step5_experiments\template_faces\faces410",
        "images_dir": r"F:\论文\my_sci\sci01\code\datasets\images",
        "labels_dir": r"F:\论文\my_sci\sci01\code\datasets\labels",
        "output_dir": "./evaluation_results",
        "detection_threshold": 0.7,  # 人脸检测阈值
        "min_track_length": 3,  # 最小轨迹长度
        "max_gap_frames": 5,  # 允许最大间隔5帧
        "cluster_threshold": 0.7,  # 聚类相似度阈值
        "frame_conflict_penalty": 1,  # 帧冲突惩罚系数 数设置为 1.0。这样，在计算冲突标签的得分时，原始分数将保持不变（乘以1.0相当于不应用任何惩罚）
        "min_valid_samples": 10,  # 模板最小有效样本数
        "norm_lower_bound": 0.5,  # 特征向量范数下限
        "norm_upper_bound": 1.5,  # 特征向量范数上限
        "sharpness_threshold": 40,  # 人脸清晰度阈值
        "min_face_size": 30,  # 最小人脸尺寸（像素）
        "margin": 0.15,  # 人脸裁剪边缘扩展比例
        "sim_threshold": 0.3,  # 相似度匹配阈值
        "vote_threshold_ratio": 0.7,  # 投票得分比例阈值
        "merge_threshold_frames": 5  # 合并阈值5帧
    }

    # 执行评估
    evaluator = NewFaceRecognitionEvaluator(config)
    metrics_template, metrics_knn, metrics_svm = evaluator.evaluate()

    print("\nEvaluation Results (Template + Similarity Threshold):")
    print("=" * 50)
    print("Detection Metrics:")
    print(f"Precision: {metrics_template['Detection_Precision']:.4f}")
    print(f"Recall: {metrics_template['Detection_Recall']:.4f}")
    print(f"F1 Score: {metrics_template['Detection_F1']:.4f}")
    print(f"TP: {metrics_template['TP_detection']}, FP: {metrics_template['FP_detection']}, FN: {metrics_template['FN_detection']}")

    print("\nRecognition Metrics:")
    print(f"Precision: {metrics_template['Recognition_Precision']:.4f}")
    print(f"Recall: {metrics_template['Recognition_Recall']:.4f}")
    print(f"F1 Score: {metrics_template['Recognition_F1']:.4f}")
    print(f"mAP: {metrics_template['mAP']:.4f}")
    print(f"TP: {metrics_template['TP_recognition']}, FP: {metrics_template['FP_recognition']}, FN: {metrics_template['FN_recognition']}")
    print(f"FPS: {metrics_template['FPS']:.2f}")

    print("\nClass-wise AP:")
    for class_name, stats in metrics_template['Class_Stats'].items():
        print(f"{class_name}: AP={stats['ap']:.4f}, Precision={stats['precision']:.4f}, Recall={stats['recall']:.4f}, Support={stats['support']}")

    print("\nEvaluation Results (KNN):")
    print("=" * 50)
    print("Detection Metrics:")
    print(f"Precision: {metrics_knn['Detection_Precision']:.4f}")
    print(f"Recall: {metrics_knn['Detection_Recall']:.4f}")
    print(f"F1 Score: {metrics_knn['Detection_F1']:.4f}")
    print(f"TP: {metrics_knn['TP_detection']}, FP: {metrics_knn['FP_detection']}, FN: {metrics_knn['FN_detection']}")

    print("\nRecognition Metrics:")
    print(f"Precision: {metrics_knn['Recognition_Precision']:.4f}")
    print(f"Recall: {metrics_knn['Recognition_Recall']:.4f}")
    print(f"F1 Score: {metrics_knn['Recognition_F1']:.4f}")
    print(f"mAP: {metrics_knn['mAP']:.4f}")
    print(f"TP: {metrics_knn['TP_recognition']}, FP: {metrics_knn['FP_recognition']}, FN: {metrics_knn['FN_recognition']}")
    print(f"FPS: {metrics_knn['FPS']:.2f}")

    print("\nClass-wise AP:")
    for class_name, stats in metrics_knn['Class_Stats'].items():
        print(f"{class_name}: AP={stats['ap']:.4f}, Precision={stats['precision']:.4f}, Recall={stats['recall']:.4f}, Support={stats['support']}")

    print("\nEvaluation Results (SVM):")
    print("=" * 50)
    print("Detection Metrics:")
    print(f"Precision: {metrics_svm['Detection_Precision']:.4f}")
    print(f"Recall: {metrics_svm['Detection_Recall']:.4f}")
    print(f"F1 Score: {metrics_svm['Detection_F1']:.4f}")
    print(f"TP: {metrics_svm['TP_detection']}, FP: {metrics_svm['FP_detection']}, FN: {metrics_svm['FN_detection']}")

    print("\nRecognition Metrics:")
    print(f"Precision: {metrics_svm['Recognition_Precision']:.4f}")
    print(f"Recall: {metrics_svm['Recognition_Recall']:.4f}")
    print(f"F1 Score: {metrics_svm['Recognition_F1']:.4f}")
    print(f"mAP: {metrics_svm['mAP']:.4f}")
    print(f"TP: {metrics_svm['TP_recognition']}, FP: {metrics_svm['FP_recognition']}, FN: {metrics_svm['FN_recognition']}")
    print(f"FPS: {metrics_svm['FPS']:.2f}")

    print("\nClass-wise AP:")
    for class_name, stats in metrics_svm['Class_Stats'].items():
        print(f"{class_name}: AP={stats['ap']:.4f}, Precision={stats['precision']:.4f}, Recall={stats['recall']:.4f}, Support={stats['support']}")