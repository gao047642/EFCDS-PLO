import os
import cv2
import numpy as np
import json
import time
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.metrics import precision_recall_curve, average_precision_score
from matplotlib import pyplot as plt
from sklearn.preprocessing import normalize
from collections import defaultdict
from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1
from sklearn.cluster import AgglomerativeClustering
try:
    from PIL import Image
    print("PIL Image imported successfully")
except ImportError:
    print("Failed to import PIL Image")


class RobustFaceTracker:
    def __init__(
            self,
            template_dir,
            detection_threshold=0.7,
            min_track_length=3,
            max_gap_frames=5,  # 改为帧数单位
            cluster_threshold=0.35,
            frame_conflict_penalty=0.5,
            min_valid_samples=10,
            norm_lower_bound=0.5,
            norm_upper_bound=1.5,
            sharpness_threshold=60,
            min_face_size=40,
            margin=0.15,
            sim_threshold=0.4,
            vote_threshold_ratio=0.5,
            merge_threshold_frames=5  # 改为帧数单位
    ):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        # 加载YOLO11人脸检测模型
        self.yolo_model = YOLO('yolov8n-face.pt').to(self.device)
        self.yolo_model.fuse()

        # 参数配置
        self.detection_threshold = detection_threshold
        self.min_track_length = min_track_length
        self.max_gap_frames = max_gap_frames  # 改为帧数单位
        self.cluster_threshold = cluster_threshold
        self.frame_conflict_penalty = frame_conflict_penalty
        self.min_valid_samples = min_valid_samples
        self.norm_lower_bound = norm_lower_bound
        self.norm_upper_bound = norm_upper_bound
        self.sharpness_threshold = sharpness_threshold
        self.min_face_size = min_face_size
        self.margin = margin
        self.sim_threshold = sim_threshold
        self.vote_threshold_ratio = vote_threshold_ratio
        self.merge_threshold_frames = merge_threshold_frames  # 改为帧数单位

        # 特征提取模型
        self.resnet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)

        # 加载模板系统
        self.templates = self._load_templates_with_quality_check(template_dir)
        print(f"Loaded templates for: {list(self.templates.keys())}")

    def _load_templates_with_quality_check(self, template_dir):
        """带质量检查的模板加载"""
        templates = {}
        for file in os.listdir(template_dir):
            if file.endswith('.npy'):
                try:
                    actor = os.path.splitext(file)[0]
                    data = np.load(os.path.join(template_dir, file))

                    # 质量过滤：去除异常特征
                    norms = np.linalg.norm(data, axis=1)
                    valid_mask = (norms > self.norm_lower_bound) & (norms < self.norm_upper_bound)
                    filtered = data[valid_mask]

                    if len(filtered) < self.min_valid_samples:
                        print(f"⚠️ 模板 {actor} 有效样本不足: {len(filtered)}")
                        continue

                    templates[actor] = normalize(filtered)
                    print(f"✅ 加载 {actor}: {len(filtered)}个样本 (原始{len(data)})")
                except Exception as e:
                    print(f"加载模板 {file} 失败: {str(e)}")
        return templates

    def _apply_frame_conflict_penalties(self, tracklets, tracklet_votes):
        """带空间重叠检查的冲突惩罚机制"""
        print(f"冲突惩罚机制")

        def _calculate_iou(box1, box2):
            """计算两个矩形框的IOU（交并比）"""
            x1_min, y1_min, x1_max, y1_max = box1
            x2_min, y2_min, x2_max, y2_max = box2

            # 计算交集区域
            inter_x1 = max(x1_min, x2_min)
            inter_y1 = max(y1_min, y2_min)
            inter_x2 = min(x1_max, x2_max)
            inter_y2 = min(y1_max, y2_max)

            inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
            if inter_area == 0:
                return 0.0

            # 计算并集区域
            area1 = (x1_max - x1_min) * (y1_max - y1_min)
            area2 = (x2_max - x2_min) * (y2_max - y2_min)
            union_area = area1 + area2 - inter_area

            return inter_area / union_area

        # 组织数据：frame_idx -> [(track_idx, box, label)]
        frame_to_tracklets = defaultdict(list)
        for track_idx, track in enumerate(tracklets):
            for frame_idx, box, _ in track:
                if track_idx in tracklet_votes:
                    top_label = max(tracklet_votes[track_idx].items(), key=lambda x: x[1])[0]
                    frame_to_tracklets[frame_idx].append((track_idx, box, top_label))

        # 检查每帧的冲突
        for frame_idx, track_data in frame_to_tracklets.items():
            if len(track_data) < 2:
                continue

            # 检查空间重叠和标签冲突
            for i in range(len(track_data)):
                for j in range(i + 1, len(track_data)):
                    tid_i, box_i, label_i = track_data[i]
                    tid_j, box_j, label_j = track_data[j]

                    # 条件1：空间重叠（IOU > 0.3）且条件2：标签相同
                    if _calculate_iou(box_i, box_j) > 0.3 and label_i == label_j:
                        # if label_i == label_j:
                        # 对冲突的tracklet应用惩罚
                        for tid in [tid_i, tid_j]:
                            if tid in tracklet_votes and label_i in tracklet_votes[tid]:
                                original_score = tracklet_votes[tid][label_i]
                                tracklet_votes[tid][label_i] *= self.frame_conflict_penalty
                                print(
                                    f"冲突惩罚: frame={frame_idx}, "
                                    f"tracklets=({tid_i},{tid_j}), "
                                    f"label='{label_i}', "
                                    f"score={original_score:.2f}->{tracklet_votes[tid][label_i]:.2f}"
                                )
        return tracklet_votes

    def _enhanced_face_detection(self, frame):
        """使用YOLO11进行人脸检测"""
        try:
            # 将OpenCV BGR格式转换为RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # 使用YOLO11检测人脸
            results = self.yolo_model(frame_rgb, verbose=False)

            # 解析检测结果
            boxes = []
            for result in results:
                for box in result.boxes:
                    if box.conf.item() > self.detection_threshold and box.cls.item() == 0:  # 假设类别0是人脸
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        boxes.append([x1, y1, x2, y2])

            return boxes
        except Exception as e:
            print(f"YOLO11检测失败: {str(e)}")
            return []

    def _nms_boxes(self, boxes, threshold=0.5):
        """改进的非极大值抑制"""
        if len(boxes) == 0:
            return []

        boxes = np.array(boxes)
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]

        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = areas.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)

            inds = np.where(ovr <= threshold)[0]
            order = order[inds + 1]

        return boxes[keep].tolist()

    def extract_embeddings(self, frame):
        """增强版特征提取"""
        boxes = self._enhanced_face_detection(frame)
        if not boxes:
            return [], []

        embeddings = []
        valid_boxes = []

        for box in boxes:
            face_img = self._crop_face(frame, box)
            if face_img is None:
                continue

            embedding = self._get_embedding(face_img)
            if embedding is not None:
                embeddings.append(embedding)
                valid_boxes.append(box)

        return valid_boxes, embeddings

    def _crop_face(self, frame, box):
        """带边缘扩展的人脸裁剪"""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box

        width = x2 - x1
        height = y2 - y1
        x1 = max(0, int(x1 - self.margin * width))
        y1 = max(0, int(y1 - self.margin * height))
        x2 = min(w, int(x2 + self.margin * width))
        y2 = min(h, int(y2 + self.margin * height))

        if x2 <= x1 or y2 <= y1:
            return None

        face = frame[y1:y2, x1:x2]
        return Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))

    def _enhance_small_image(self, face_img):
        """图像增强函数，可根据需求调整增强方法"""
        img_np = np.array(face_img)
        # 示例：使用直方图均衡化进行增强
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        gray_eq = cv2.equalizeHist(gray)
        img_eq = cv2.merge([gray_eq, gray_eq, gray_eq])
        return Image.fromarray(img_eq)

    def _get_embedding(self, face_img):
        """带自适应增强和质量检查的特征提取"""
        try:
            img_np = np.array(face_img)
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

            # 质量过滤
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
            if sharpness < self.sharpness_threshold:
                # print(f"⚠️ 丢弃低质量人脸 (清晰度: {sharpness:.1f})")
                return None

            h, w = gray.shape
            if h < self.min_face_size or w < self.min_face_size:
                # 小分辨率图像，进行增强处理
                face_img = self._enhance_small_image(face_img)

            # 自适应增强
            gray_eq = cv2.equalizeHist(gray)
            img_eq = cv2.merge([gray_eq, gray_eq, gray_eq])
            face_img_eq = Image.fromarray(img_eq)

            face_tensor = self._preprocess_face(face_img_eq)

            with torch.no_grad():
                embedding = self.resnet(face_tensor.to(self.device)).cpu().numpy()[0]
            return embedding / np.linalg.norm(embedding)
        except Exception as e:
            print(f"特征提取失败: {str(e)}")
            return None

    def _preprocess_face(self, face_img):
        """增强的预处理"""
        try:
            face_resized = face_img.resize((160, 160))
            img_np = np.array(face_resized).astype(np.float32) / 255.0
            img_np = (img_np - img_np.mean()) / (img_np.std() + 1e-6)
            img_np = np.transpose(img_np, (2, 0, 1))
            return torch.tensor(img_np, dtype=torch.float32).unsqueeze(0)
        except Exception as e:
            print(f"预处理失败: {str(e)}")
            return None

    def process_images(self, image_dir, output_json, max_images=2000):
        """处理图片目录中的所有图片"""
        try:
            image_files = []
            for root, dirs, files in os.walk(image_dir):
                for file in files:
                    if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        image_files.append(os.path.join(root, file))

            if not image_files:
                raise ValueError(f"目录中没有找到图片文件: {image_dir}")

            image_files = image_files[:max_images]
            frame_data = {}

            with tqdm(total=len(image_files), desc="处理进度") as pbar:
                for idx, img_path in enumerate(image_files):
                    try:
                        pil_img = Image.open(img_path)
                        frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

                        boxes, embeddings = self.extract_embeddings(frame)
                        if boxes:
                            frame_data[idx] = (boxes, embeddings)
                            # print(f"图片 {os.path.basename(img_path)}: 检测到 {len(boxes)} 人脸")
                    except Exception as e:
                        print(f"处理图片 {img_path} 失败: {str(e)}")

                    pbar.update(1)

            tracklets = self._generate_enhanced_tracklets(frame_data, max_gap=self.max_gap_frames)  # 使用帧数阈值
            print(f"生成 {len(tracklets)} 条有效轨迹")

            all_votes = {}
            for track_idx, track in enumerate(tracklets):
                all_votes[track_idx] = self._collect_tracklet_votes(track)

            all_votes = self._apply_frame_conflict_penalties(tracklets, all_votes)

            results = []
            for track_idx, track in enumerate(tracklets):
                label = self._determine_final_label(all_votes[track_idx], len(track))
                frames = [item[0] for item in track]
                bboxes = [item[1] for item in track]

                results.append({
                    'frames': frames,
                    'bboxes': bboxes,
                    'label': label,
                    'track_length': len(track),
                    'time_span': len(track)
                })

            results = self._postprocess_tracks(results)

            with open(output_json, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

            print(f"结果保存至: {output_json}")
            return results

        except Exception as e:
            print(f"图片处理失败: {str(e)}")
            return []

    def _collect_tracklet_votes(self, tracklet):
        """收集tracklet中所有人脸对各个模板的投票"""
        votes = defaultdict(float)
        embeddings = [item[2] for item in tracklet]

        for emb in embeddings:
            for name, templates in self.templates.items():
                sim = np.max(np.dot(templates, emb))
                votes[name] += sim

        return votes

    def _determine_final_label(self, votes, track_length):
        """根据投票结果确定最终标签"""
        if not votes:
            return 'unknown'

        max_score = max(votes.values()) if votes else 0
        if max_score == 0:
            return 'unknown'

        normalized_scores = {k: v / max_score for k, v in votes.items()}
        best_label, best_score = max(normalized_scores.items(), key=lambda x: x[1])

        vote_threshold = self.vote_threshold_ratio * track_length
        if best_score >= self.sim_threshold and votes[best_label] >= vote_threshold:
            return best_label
        return 'unknown'

    def _generate_enhanced_tracklets(self, frame_data, max_gap):
        """增强的轨迹生成算法（使用帧数间隔）"""
        all_data = []
        for frame_idx, (boxes, embeddings) in frame_data.items():
            all_data.extend(zip([frame_idx] * len(boxes), boxes, embeddings))

        if len(all_data) < self.min_track_length:
            return []

        X = np.array([d[2] for d in all_data])

        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric='cosine',
            linkage='average',
            distance_threshold=self.cluster_threshold
        ).fit(X)

        clusters = defaultdict(list)
        for idx, label in enumerate(clustering.labels_):
            clusters[label].append(all_data[idx])

        final_tracks = []
        for track in clusters.values():
            track = sorted(track, key=lambda x: x[0])

            sub_tracks = []
            current = [track[0]]
            for i in range(1, len(track)):
                gap = track[i][0] - track[i - 1][0]
                if gap <= max_gap:  # 直接比较帧号差值
                    current.append(track[i])
                else:
                    if len(current) >= self.min_track_length:
                        sub_tracks.append(current)
                    current = [track[i]]

            if len(current) >= self.min_track_length:
                sub_tracks.append(current)

            final_tracks.extend(sub_tracks)

        return final_tracks

    def _postprocess_tracks(self, tracks):
        """轨迹后处理（合并相邻轨迹，使用帧数阈值）"""
        if not tracks:
            return tracks

        person_tracks = defaultdict(list)
        for track in tracks:
            person_tracks[track['label']].append(track)

        merged = []
        for person, ptracks in person_tracks.items():
            ptracks = sorted(ptracks, key=lambda x: min(x['frames']))

            current = ptracks[0]
            for track in ptracks[1:]:
                last_frame = max(current['frames'])
                first_frame = min(track['frames'])
                gap_frames = first_frame - last_frame  # 直接计算帧数差

                if gap_frames <= self.merge_threshold_frames:
                    current['frames'].extend(track['frames'])
                    current['bboxes'].extend(track['bboxes'])
                    current['track_length'] += track['track_length']
                    current['time_span'] += track['time_span']
                else:
                    merged.append(current)
                    current = track
            merged.append(current)

        return merged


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
            sim_threshold=config["sim_threshold"],
            vote_threshold_ratio=config["vote_threshold_ratio"],
            merge_threshold_frames=config["merge_threshold_frames"]
        )

        # 用于存储模板特征（用于分类验证）
        self.template_features = self._load_template_features(config["template_dir"])
        self.frame_data = {}  # 存储每帧检测结果用于轨迹生成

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

    def _process_tracklets(self):
        """处理轨迹并应用冲突惩罚机制"""
        # 生成增强轨迹
        tracklets = self.tracker._generate_enhanced_tracklets(self.frame_data, max_gap=self.config["max_gap_frames"])
        print(f"生成 {len(tracklets)} 条有效轨迹")

        # 收集轨迹投票
        all_votes = {}
        for track_idx, track in enumerate(tracklets):
            all_votes[track_idx] = self.tracker._collect_tracklet_votes(track)

        # 应用冲突惩罚
        all_votes = self.tracker._apply_frame_conflict_penalties(tracklets, all_votes)

        # 确定最终标签
        results = []
        for track_idx, track in enumerate(tracklets):
            label = self.tracker._determine_final_label(all_votes[track_idx], len(track))
            frames = [item[0] for item in track]
            bboxes = [item[1] for item in track]

            results.append({
                'frames': frames,
                'bboxes': bboxes,
                'label': label,
                'track_length': len(track),
                'time_span': len(track)
            })

        return results

    def evaluate(self):
        """执行评估（支持轨迹跟踪）"""
        results = []
        total_time = 0
        iou_threshold = 0.5

        # 首先收集所有帧的检测结果
        for img_name, gt_boxes in tqdm(self.gt_data.items(), desc="Processing Frames"):
            img_path = os.path.join(self.config["images_dir"], img_name)
            img = cv2.imread(img_path)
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

            # 存储检测结果用于轨迹生成
            if pred_boxes:
                self.frame_data[frame_idx] = (pred_boxes, embeddings)

            # 记录当前帧的匹配结果（用于基础评估）
            self._record_frame_results(results, img_name, pred_boxes, embeddings, gt_boxes_xyxy, iou_threshold)

        # 处理轨迹并获取跟踪结果
        track_results = self._process_tracklets()
        print(f"轨迹处理完成，共 {len(track_results)} 条轨迹")

        # 将轨迹结果合并到评估结果中
        for track in track_results:
            for frame_idx, bbox in zip(track['frames'], track['bboxes']):
                img_name = list(self.gt_data.keys())[frame_idx]
                results.append({
                    'image': img_name,
                    'gt_class': None,  # 轨迹结果不参与基础评估
                    'pred_class': track['label'],
                    'iou': 0,
                    'is_tp': False,
                    'confidence': 1.0,  # 轨迹结果置信度设为1
                    'is_detected': True,
                    'is_track': True  # 标记为轨迹结果
                })

        # 计算指标
        metrics = self._calculate_metrics(results, total_time)
        self._save_results(metrics, pd.DataFrame(results))
        self._plot_curves(pd.DataFrame(results))

        return metrics

    def _record_frame_results(self, results, img_name, pred_boxes, embeddings, gt_boxes_xyxy, iou_threshold):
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
            pred_class, confidence = self._predict_face_class(emb)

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

        # 轨迹指标
        track_results = df[df['is_track'] == True]
        track_stats = {
            'total_tracks': len(track_results),
            'unique_labels': track_results['pred_class'].nunique()
        }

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
            'Track_Stats': track_stats,
            'Class_Stats': class_stats
        }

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

        # 保存轨迹统计
        track_stats_df = pd.DataFrame([metrics['Track_Stats']])
        track_stats_df.to_csv(os.path.join(self.config["output_dir"], 'track_stats.csv'), index=False)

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
    # 配置参数 - 移除了PCA相关参数
    config = {
        "template_dir": r"F:\论文\my_sci\sci01\code\Step5_experiments\template_faces\faces300",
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
        "sharpness_threshold": 20,  # 人脸清晰度阈值
        "min_face_size": 10,  # 最小人脸尺寸（像素）
        "margin": 0.15,  # 人脸裁剪边缘扩展比例
        "sim_threshold": 0.3,  # 相似度匹配阈值
        "vote_threshold_ratio": 0.1,  # 投票得分比例阈值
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

    print("\nTrack Stats:")
    print(f"Total Tracks: {metrics['Track_Stats']['total_tracks']}")
    print(f"Unique Labels: {metrics['Track_Stats']['unique_labels']}")

    print("\nClass-wise AP:")
    for class_name, stats in metrics['Class_Stats'].items():
        print(f"{class_name}: AP={stats['ap']:.4f}, Precision={stats['precision']:.4f}, Recall={stats['recall']:.4f}, Support={stats['support']}")