import os
import cv2
import numpy as np
import torch
import json
from sklearn.cluster import AgglomerativeClustering
from facenet_pytorch import InceptionResnetV1
from tqdm import tqdm
from sklearn.preprocessing import normalize
from collections import defaultdict, Counter
from ultralytics import YOLO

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
            min_valid_samples=10,
            norm_lower_bound=0.5,
            norm_upper_bound=1.5,
            sharpness_threshold=60,
            min_face_size=40,
            margin=0.15,
            sim_threshold=0.4,
            vote_threshold_ratio=0.5,
            enable_multi_scale=False  # 新增参数，默认不启用多尺度特征融合
    ):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        # 加载YOLO11人脸检测模型
        self.yolo_model = YOLO('yolov8n-face.pt').to(self.device)
        self.yolo_model.fuse()

        # 参数配置
        self.detection_threshold = detection_threshold
        self.min_valid_samples = min_valid_samples
        self.norm_lower_bound = norm_lower_bound
        self.norm_upper_bound = norm_upper_bound
        self.sharpness_threshold = sharpness_threshold
        self.min_face_size = min_face_size
        self.margin = margin
        self.sim_threshold = sim_threshold
        self.vote_threshold_ratio = vote_threshold_ratio
        self.enable_multi_scale = enable_multi_scale  # 新增参数

        # 特征提取模型
        self.resnet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)

        # 加载模板系统
        self.templates = self._load_templates_with_quality_check(template_dir)
        print(f"Loaded templates for: {list(self.templates.keys())}")

        # 轨迹跟踪相关
        self.trackers = []
        self.tracked_labels = []
        self.tracked_embeddings = []
        self.track_id_counter = 0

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

    def _get_embedding(self, face_img):
        """带自适应增强和质量检查的特征提取，增加多尺度特征融合"""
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
                # print(f"⚠️ 丢弃小尺寸人脸 ({w}x{h})")
                return None

            # 自适应增强
            gray_eq = cv2.equalizeHist(gray)
            img_eq = cv2.merge([gray_eq, gray_eq, gray_eq])
            face_img_eq = Image.fromarray(img_eq)

            if self.enable_multi_scale:
                # 定义多尺度列表
                scales = [0.8, 1.0, 1.2]
                all_embeddings = []

                for scale in scales:
                    # 调整图像尺度
                    new_size = (int(face_img_eq.width * scale), int(face_img_eq.height * scale))
                    face_img_scaled = face_img_eq.resize(new_size)

                    face_tensor = self._preprocess_face(face_img_scaled)

                    if face_tensor is not None:
                        with torch.no_grad():
                            embedding = self.resnet(face_tensor.to(self.device)).cpu().numpy()[0]
                        all_embeddings.append(embedding / np.linalg.norm(embedding))

                # 特征融合（简单平均）
                if all_embeddings:
                    final_embedding = np.mean(all_embeddings, axis=0)
                    return final_embedding / np.linalg.norm(final_embedding)
                else:
                    return None
            else:
                face_tensor = self._preprocess_face(face_img_eq)
                if face_tensor is not None:
                    with torch.no_grad():
                        embedding = self.resnet(face_tensor.to(self.device)).cpu().numpy()[0]
                    return embedding / np.linalg.norm(embedding)
                else:
                    return None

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
            all_votes = []

            # 创建并清空unknown文件夹
            unknown_folder = 'unknown'
            if not os.path.exists(unknown_folder):
                os.makedirs(unknown_folder)
            for filename in os.listdir(unknown_folder):
                file_path = os.path.join(unknown_folder, filename)
                try:
                    if os.path.isfile(file_path):
                        os.unlink(file_path)
                except Exception as e:
                    print(f"删除文件 {file_path} 失败: {str(e)}")

            with tqdm(total=len(image_files), desc="处理进度") as pbar:
                for idx, img_path in enumerate(image_files):
                    try:
                        pil_img = Image.open(img_path)
                        frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

                        # 更新跟踪器
                        self._update_trackers(frame)

                        # 检测新的人脸
                        boxes, embeddings = self.extract_embeddings(frame)
                        new_boxes, new_embeddings = [], []
                        for box, embedding in zip(boxes, embeddings):
                            if not self._is_tracked(box):
                                new_boxes.append(box)
                                new_embeddings.append(embedding)
                                # 初始化新的跟踪器
                                tracker = cv2.TrackerKCF_create()
                                tracker.init(frame, tuple(box))
                                self.trackers.append(tracker)
                                self.tracked_labels.append('unknown')
                                self.tracked_embeddings.append(embedding)
                                self.track_id_counter += 1

                        # 处理新检测到的人脸
                        for box, embedding in zip(new_boxes, new_embeddings):
                            votes = self._collect_votes(embedding)
                            label = self._determine_final_label(votes)
                            all_votes.append({
                                'image_path': img_path,
                                'box': box,
                                'label': label
                            })
                            if label == 'unknown':
                                face = self._crop_face(frame, box)
                                if face is not None:
                                    face_np = np.array(face)
                                    face_bgr = cv2.cvtColor(face_np, cv2.COLOR_RGB2BGR)
                                    base_name = os.path.basename(img_path).split('.')[0]
                                    save_path = os.path.join(unknown_folder, f"{base_name}_frame_{idx}_face_{len(all_votes)-1}.jpg")
                                    cv2.imwrite(save_path, face_bgr)

                        # 处理跟踪中的人脸
                        for i, tracker in enumerate(self.trackers):
                            success, box = tracker.update(frame)
                            if success:
                                box = [int(x) for x in box]
                                embedding = self.tracked_embeddings[i]
                                votes = self._collect_votes(embedding)
                                # 考虑轨迹的时空一致性
                                votes[self.tracked_labels[i]] += 1.0
                                label = self._determine_final_label(votes)
                                all_votes.append({
                                    'image_path': img_path,
                                    'box': box,
                                    'label': label
                                })
                                self.tracked_labels[i] = label
                                if label == 'unknown':
                                    face = self._crop_face(frame, box)
                                    if face is not None:
                                        face_np = np.array(face)
                                        face_bgr = cv2.cvtColor(face_np, cv2.COLOR_RGB2BGR)
                                        base_name = os.path.basename(img_path).split('.')[0]
                                        save_path = os.path.join(unknown_folder, f"{base_name}_frame_{idx}_face_{len(all_votes)-1}.jpg")
                                        cv2.imwrite(save_path, face_bgr)

                    except Exception as e:
                        print(f"处理图片 {img_path} 失败: {str(e)}")

                    pbar.update(1)

            with open(output_json, 'w', encoding='utf-8') as f:
                json.dump(all_votes, f, indent=2, ensure_ascii=False)

            print(f"结果保存至: {output_json}")
            return all_votes

        except Exception as e:
            print(f"图片处理失败: {str(e)}")
            return []

    def _update_trackers(self, frame):
        """更新跟踪器"""
        new_trackers = []
        new_tracked_labels = []
        new_tracked_embeddings = []
        for i, tracker in enumerate(self.trackers):
            success, box = tracker.update(frame)
            if success:
                new_trackers.append(tracker)
                new_tracked_labels.append(self.tracked_labels[i])
                new_tracked_embeddings.append(self.tracked_embeddings[i])
        self.trackers = new_trackers
        self.tracked_labels = new_tracked_labels
        self.tracked_embeddings = new_tracked_embeddings

    def _is_tracked(self, box):
        """检查人脸是否已经被跟踪"""
        for tracker in self.trackers:
            success, tracked_box = tracker.update(np.zeros((10, 10, 3), dtype=np.uint8))
            if success:
                iou = self._calculate_iou(box, [int(x) for x in tracked_box])
                if iou > 0.1:
                    return True
        return False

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

    def _collect_votes(self, embedding):
        """收集人脸对各个模板的投票"""
        votes = defaultdict(float)
        for name, templates in self.templates.items():
            sim = np.max(np.dot(templates, embedding))
            votes[name] += sim
        return votes

    def _determine_final_label(self, votes):
        """根据投票结果确定最终标签"""
        if not votes:
            return 'unknown'

        max_score = max(votes.values()) if votes else 0
        if max_score == 0:
            return 'unknown'

        normalized_scores = {k: v / max_score for k, v in votes.items()}
        best_label, best_score = max(normalized_scores.items(), key=lambda x: x[1])

        if best_score >= self.sim_threshold:
            return best_label
        return 'unknown'


if __name__ == "__main__":
    # 配置参数
    config = {
        "template_dir": r"F:\论文\my_sci\sci01\code\Step5_experiments\template_faces\faces410",
        "image_dir": r"F:\论文\my_sci\sci01\code\datasets\images",
        "output_json": "./enhanced_tracking_results.json",
        "max_images": 5000
    }

    # 可调参数（使用帧数单位）
    tracking_params = {
        "detection_threshold": 0.7,  # 人脸检测阈值
        "min_valid_samples": 10,  # 模板最小有效样本数
        "norm_lower_bound": 0.5,  # 特征向量范数下限
        "norm_upper_bound": 1.5,  # 特征向量范数上限
        "sharpness_threshold": 40,  # 人脸清晰度阈值
        "min_face_size": 30,  # 最小人脸尺寸（像素）
        "margin": 0.15,  # 人脸裁剪边缘扩展比例
        "sim_threshold": 0.3,  # 相似度匹配阈值
        "vote_threshold_ratio": 0.4,  # 投票得分比例阈值
        "enable_multi_scale": False  # 新增参数，默认不启用多尺度特征融合
    }

    # 初始化跟踪器
    tracker = RobustFaceTracker(
        template_dir=config["template_dir"],
        **tracking_params
    )

    # 处理图片
    results = tracker.process_images(
        config["image_dir"],
        config["output_json"],
        max_images=config["max_images"]
    )