import json
import os
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, average_precision_score
from matplotlib import pyplot as plt


class JSONMetricsCalculator:
    def __init__(self, json_path, labels_dir, images_dir, output_dir):
        """
        初始化性能指标计算器

        参数:
            json_path: JSON结果文件路径
            labels_dir: 标注文件目录
            images_dir: 图片目录
            output_dir: 输出目录
        """
        self.json_path = json_path
        self.labels_dir = labels_dir
        self.images_dir = images_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # 加载JSON结果
        with open(json_path, 'r', encoding='utf-8') as f:
            self.tracking_results = json.load(f)

        # 加载类别和标注数据
        self.classes = self._load_classes()
        self.gt_data = self._load_annotations()

        # 初始化结果存储
        self.results = []

    def _load_classes(self):
        """加载类别文件"""
        classes_path = os.path.join(self.labels_dir, "classes.txt")
        if not os.path.exists(classes_path):
            raise FileNotFoundError(f"Classes file not found at {classes_path}")

        with open(classes_path, 'r', encoding='utf-8') as f:
            classes = [line.strip() for line in f.readlines() if line.strip()]
        return classes

    def _load_annotations(self):
        """加载所有标注数据"""
        gt_data = {}
        valid_classes = set(self.classes)

        for label_file in os.listdir(self.labels_dir):
            if label_file.endswith('.txt') and label_file != 'classes.txt':
                img_name = label_file.replace('.txt', '.jpg')
                img_path = os.path.join(self.images_dir, img_name)
                if not os.path.exists(img_path):
                    continue

                with open(os.path.join(self.labels_dir, label_file), 'r', encoding='utf-8') as f:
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

    def _get_predicted_boxes_for_image(self, img_name):
        """从跟踪结果中获取指定图片的预测框"""
        predicted_boxes = []

        for track in self.tracking_results:
            if 'frames' not in track or 'bboxes' not in track or 'label' not in track:
                continue

            # 获取图片索引（假设JSON中的frames字段是图片索引）
            # 这里需要根据实际情况调整，可能需要从图片文件名映射到索引
            img_index = int(os.path.splitext(img_name)[0])  # 假设文件名是数字.jpg

            if img_index in track['frames']:
                idx = track['frames'].index(img_index)
                bbox = track['bboxes'][idx]
                predicted_boxes.append({
                    'bbox': bbox,
                    'class_name': track['label'],
                    'confidence': 1.0  # JSON结果可能没有置信度，设为1.0
                })

        return predicted_boxes

    def evaluate(self):
        """执行评估"""
        iou_threshold = 0.5

        for img_name, gt_boxes in self.gt_data.items():
            img_path = os.path.join(self.images_dir, img_name)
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

            # 获取预测框
            pred_boxes = self._get_predicted_boxes_for_image(img_name)

            # 初始化匹配状态
            gt_matched = [False] * len(gt_boxes_xyxy)
            pred_matched = [False] * len(pred_boxes) if pred_boxes else []

            # 匹配预测和GT
            for i, pred_box in enumerate(pred_boxes):
                best_iou = 0
                best_gt_idx = -1

                for j, gt_box in enumerate(gt_boxes_xyxy):
                    if gt_matched[j]:
                        continue

                    iou = self._calculate_iou(pred_box['bbox'], gt_box['bbox'])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = j

                if best_iou >= iou_threshold:
                    gt_matched[best_gt_idx] = True
                    pred_matched[i] = True

                    # 检查分类是否正确
                    is_correct = (pred_box['class_name'] == gt_boxes_xyxy[best_gt_idx]['class_name'])

                    self.results.append({
                        'image': img_name,
                        'gt_class': gt_boxes_xyxy[best_gt_idx]['class_name'],
                        'pred_class': pred_box['class_name'],
                        'iou': best_iou,
                        'is_tp': is_correct,  # 只有分类正确才算TP
                        'confidence': pred_box.get('confidence', 1.0),
                        'is_detected': True  # 标记是否检测到（不论分类是否正确）
                    })
                else:
                    # FP（检测到但未匹配任何GT）
                    self.results.append({
                        'image': img_name,
                        'gt_class': None,
                        'pred_class': pred_box['class_name'],
                        'iou': 0,
                        'is_tp': False,
                        'confidence': pred_box.get('confidence', 1.0),
                        'is_detected': True
                    })

            # 记录未匹配的GT (FN)
            for j, matched in enumerate(gt_matched):
                if not matched:
                    self.results.append({
                        'image': img_name,
                        'gt_class': gt_boxes_xyxy[j]['class_name'],
                        'pred_class': None,
                        'iou': 0,
                        'is_tp': False,
                        'confidence': 0,
                        'is_detected': False
                    })

        # 计算基础指标
        df = pd.DataFrame(self.results)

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
        # 保存指标
        metrics_df = pd.DataFrame([metrics])
        metrics_df.to_csv(os.path.join(self.output_dir, 'metrics_from_json.csv'), index=False)

        # 保存详细结果
        df.to_csv(os.path.join(self.output_dir, 'detailed_results_from_json.csv'), index=False)

        # 保存类别统计
        class_stats_df = pd.DataFrame(metrics['Class_Stats']).T
        class_stats_df.to_csv(os.path.join(self.output_dir, 'class_stats_from_json.csv'))

    def _plot_curves(self, df):
        """绘制曲线图"""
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
                plt.title('Detection Precision-Recall Curve (from JSON)')
                plt.savefig(os.path.join(self.output_dir, 'det_pr_curve_from_json.jpg'))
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
                    plt.title('Recognition Precision-Recall Curve (from JSON)')
                    plt.savefig(os.path.join(self.output_dir, 'rec_pr_curve_from_json.jpg'))
                    plt.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Calculate performance metrics from JSON tracking results')
    parser.add_argument('--json_path', type=str, required=True, help='Path to JSON tracking results file')
    parser.add_argument('--labels_dir', type=str, required=True, help='Path to YOLO labels directory')
    parser.add_argument('--images_dir', type=str, required=True, help='Path to images directory')
    parser.add_argument('--output_dir', type=str, default='json_evaluation_results',
                        help='Output directory for results')

    args = parser.parse_args()

    # 执行评估
    evaluator = JSONMetricsCalculator(
        json_path=args.json_path,
        labels_dir=args.labels_dir,
        images_dir=args.images_dir,
        output_dir=args.output_dir
    )
    metrics = evaluator.evaluate()

    print("\nEvaluation Results from JSON:")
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

    print("\nClass-wise AP:")
    for class_name, stats in metrics['Class_Stats'].items():
        print(
            f"{class_name}: AP={stats['ap']:.4f}, Precision={stats['precision']:.4f}, Recall={stats['recall']:.4f}, Support={stats['support']}")