import os
import cv2
import numpy as np
import json
import time
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import precision_recall_curve, average_precision_score
from matplotlib import pyplot as plt
from yolo_annotation_old import RobustFaceTracker
from sklearn.preprocessing import normalize


class FaceRecognitionEvaluator:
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
            pca_components=config["pca_components"],
            sim_threshold=config["sim_threshold"],
            vote_threshold_ratio=config["vote_threshold_ratio"],
            merge_threshold_frames=config["merge_threshold_frames"]
        )

        # 用于存储模板特征（用于分类验证）
        self.template_features = self._load_template_features(config["template_dir"])

    def _load_template_features(self, template_dir):
        """加载模板特征用于分类验证"""
        features = {}
        for file in os.listdir(template_dir):
            if file.endswith('.npy'):
                name = os.path.splitext(file)[0]
                data = np.load(os.path.join(template_dir, file))
                features[name] = normalize(data)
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

    def _predict_face_class(self, embedding):
        """预测人脸类别"""
        if not hasattr(self, 'template_features') or not self.template_features:
            return 'unknown', 0.0

        max_sim = -1
        best_class = 'unknown'

        for name, templates in self.template_features.items():
            sim = np.max(np.dot(templates, embedding))
            if sim > max_sim:
                max_sim = sim
                best_class = name

        return best_class, max_sim

    def evaluate(self):
        """执行评估（修正版）"""
        results = []
        total_time = 0
        iou_threshold = 0.5

        for img_name, gt_boxes in tqdm(self.gt_data.items(), desc="Evaluating"):
            img_path = os.path.join(self.config["images_dir"], img_name)
            img = cv2.imread(img_path)
            if img is None:
                print(f"无法加载图片: {img_path}")
                continue

            h, w = img.shape[:2]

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

            # 初始化匹配状态
            gt_matched = [False] * len(gt_boxes_xyxy)
            pred_matched = [False] * len(pred_boxes) if pred_boxes else []

            # 匹配预测和GT
            for i, (pred_box, emb) in enumerate(zip(pred_boxes, embeddings) if pred_boxes else []):
                best_iou = 0
                best_gt_idx = -1

                for j, gt_box in enumerate(gt_boxes_xyxy):
                    if gt_matched[j]:
                        continue

                    iou = self._calculate_iou(pred_box, gt_box['bbox'])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = j

                # 预测类别和置信度
                pred_class, confidence = self._predict_face_class(emb)

                if best_iou >= iou_threshold:
                    gt_matched[best_gt_idx] = True
                    pred_matched[i] = True

                    # 检查分类是否正确
                    is_correct = (pred_class == gt_boxes_xyxy[best_gt_idx]['class_name'])

                    results.append({
                        'image': img_name,
                        'gt_class': gt_boxes_xyxy[best_gt_idx]['class_name'],
                        'pred_class': pred_class,
                        'iou': best_iou,
                        'is_tp': is_correct,  # 只有分类正确才算TP
                        'confidence': confidence,
                        'is_detected': True  # 标记是否检测到（不论分类是否正确）
                    })
                else:
                    # FP（检测到但未匹配任何GT）
                    results.append({
                        'image': img_name,
                        'gt_class': None,
                        'pred_class': pred_class,
                        'iou': 0,
                        'is_tp': False,
                        'confidence': confidence,
                        'is_detected': True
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
                        'is_detected': False
                    })

        # 计算基础指标
        df = pd.DataFrame(results)
        fps = len(self.gt_data) / total_time if total_time > 0 else 0

        # 检测指标（不考虑分类）
        tp_det = len(df[df['is_detected'] == True])
        fp_det = len(df[(df['is_detected'] == True) & (df['gt_class'].isnull())])
        fn_det = len(df[(df['is_detected'] == False) & (~df['gt_class'].isnull())])

        precision_det = tp_det / (tp_det + fp_det) if (tp_det + fp_det) > 0 else 0
        recall_det = tp_det / (tp_det + fn_det) if (tp_det + fn_det) > 0 else 0
        f1_det = 2 * (precision_det * recall_det) / (precision_det + recall_det) if (
                                                                                                precision_det + recall_det) > 0 else 0

        # 识别指标（考虑分类）
        tp = len(df[df['is_tp'] == True])
        fp = len(df[(df['is_detected'] == True) & (df['is_tp'] == False)])
        fn = len(df[(df['is_detected'] == False) & (~df['gt_class'].isnull())])

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        # 标准mAP计算（按类别）
        aps = []
        class_stats = {}
        for class_name in self.classes:
            class_df = df[df['gt_class'] == class_name]
            if len(class_df) == 0:
                class_stats[class_name] = {'ap': 0, 'support': 0}
                continue

            # 正样本：分类正确且IoU>=阈值
            y_true = ((class_df['pred_class'] == class_name) & (class_df['iou'] >= iou_threshold)).astype(int).values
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

        # 保存结果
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

        self._save_results(metrics, df)
        self._plot_curves(df)

        return metrics

    def _save_results(self, metrics, df):
        """保存结果到CSV"""
        os.makedirs(self.config["output_dir"], exist_ok=True)

        # 保存指标
        metrics_df = pd.DataFrame([metrics])
        metrics_df.to_csv(os.path.join(self.config["output_dir"], 'metrics.csv'), index=False)

        # 保存详细结果
        df.to_csv(os.path.join(self.config["output_dir"], 'detailed_results.csv'), index=False)

        # 保存类别统计
        class_stats_df = pd.DataFrame(metrics['Class_Stats']).T
        class_stats_df.to_csv(os.path.join(self.config["output_dir"], 'class_stats.csv'))

    def _plot_curves(self, df):
        """绘制曲线图"""
        os.makedirs(self.config["output_dir"], exist_ok=True)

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
                plt.title('Detection Precision-Recall Curve')
                plt.savefig(os.path.join(self.config["output_dir"], 'det_pr_curve.jpg'))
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
                    plt.title('Recognition Precision-Recall Curve')
                    plt.savefig(os.path.join(self.config["output_dir"], 'rec_pr_curve.jpg'))
                    plt.close()


if __name__ == "__main__":
    # 配置参数
    config = {
        "template_dir": r"F:\论文\my_sci\sci01\code\Step4_images_annotation",
        "images_dir": r"F:\论文\my_sci\sci01\code\datasets\images",
        "labels_dir": r"F:\论文\my_sci\sci01\code\datasets\labels",
        "output_dir": "./evaluation_results",
        "detection_threshold": 0.7,  # 人脸检测阈值
        "min_track_length": 2,  # 最小轨迹长度
        "max_gap_frames": 5,  # 允许最大间隔5帧
        "cluster_threshold": 0.3,  # 聚类相似度阈值
        "frame_conflict_penalty": 0.5,  # 帧冲突惩罚系数 数设置为 1.0。这样，在计算冲突标签的得分时，原始分数将保持不变（乘以1.0相当于不应用任何惩罚）
        "min_valid_samples": 25,  # 模板最小有效样本数
        "norm_lower_bound": 0.5,  # 特征向量范数下限
        "norm_upper_bound": 1.5,  # 特征向量范数上限
        "sharpness_threshold": 45,  # 人脸清晰度阈值
        "min_face_size": 30,  # 最小人脸尺寸（像素）
        "margin": 0.15,  # 人脸裁剪边缘扩展比例
        "pca_components": 256,  # PCA降维维度
        "sim_threshold": 0.3,  # 相似度匹配阈值
        "vote_threshold_ratio": 0.3,  # 投票得分比例阈值
        "merge_threshold_frames": 5  # 合并阈值5帧
    }

    # 执行评估
    evaluator = FaceRecognitionEvaluator(config)
    metrics = evaluator.evaluate()

    print("\nEvaluation Results:")
    print("=" * 50)
    print("Detection Metrics:")
    print(f"Precision: {metrics['Detection_Precision']:.4f}")
    print(f"Recall: {metrics['Detection_Recall']:.4f}")
    print(f"F1 Score: {metrics['Detection_F1']:.4f}")
    print(f"TP: {metrics['TP_detection']}, FP: {metrics['FP_detection']}, FN: {metrics['FN_detection']}")

    print("\nRecognition Metrics:")
    print(f"Precision: {metrics['Recognition_Precision']:.4f}")
    print(f"Recall: {metrics['Recognition_Recall']:.4f}")
    print(f"F1 Score: {metrics['Recognition_F1']:.4f}")
    print(f"mAP: {metrics['mAP']:.4f}")
    print(f"TP: {metrics['TP_recognition']}, FP: {metrics['FP_recognition']}, FN: {metrics['FN_recognition']}")
    print(f"FPS: {metrics['FPS']:.2f}")

    print("\nClass-wise AP:")
    for class_name, stats in metrics['Class_Stats'].items():
        print(
            f"{class_name}: AP={stats['ap']:.4f}, Precision={stats['precision']:.4f}, Recall={stats['recall']:.4f}, Support={stats['support']}")