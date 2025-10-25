import os
import cv2
import numpy as np
import torch
import json
import dlib
from sklearn.cluster import AgglomerativeClustering
from facenet_pytorch import InceptionResnetV1
from PIL import Image
from tqdm import tqdm
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from collections import defaultdict, Counter


class RobustFaceTracker:
    def __init__(
        self,
        template_dir,
        detection_threshold=0.7,
        min_track_length=3,
        max_gap_seconds=3,
        cluster_threshold=0.35,
        frame_conflict_penalty=0.5,
        min_valid_samples=10,
        norm_lower_bound=0.5,
        norm_upper_bound=1.5,
        sharpness_threshold=60,
        min_face_size=40,
        margin=0.15,
        pca_components=50,
        sim_threshold=0.4,
        vote_threshold_ratio=0.5,
        merge_threshold=2.0
    ):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        # 使用已有的dlib模型
        self.detector = dlib.get_frontal_face_detector()
        self.landmark_predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
        self.face_recognizer = dlib.face_recognition_model_v1("dlib_face_recognition_resnet_model_v1.dat")

        # 参数配置
        self.detection_threshold = detection_threshold
        self.min_track_length = min_track_length
        self.max_gap_seconds = max_gap_seconds
        self.cluster_threshold = cluster_threshold
        self.frame_conflict_penalty = frame_conflict_penalty
        self.min_valid_samples = min_valid_samples
        self.norm_lower_bound = norm_lower_bound
        self.norm_upper_bound = norm_upper_bound
        self.sharpness_threshold = sharpness_threshold
        self.min_face_size = min_face_size
        self.margin = margin
        self.pca_components = pca_components
        self.sim_threshold = sim_threshold
        self.vote_threshold_ratio = vote_threshold_ratio
        self.merge_threshold = merge_threshold

        # 特征提取模型
        self.resnet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)

        # 加载模板系统
        self.templates = self._load_templates_with_quality_check(template_dir)
        print(f"Loaded templates for: {list(self.templates.keys())}")

        # 动态特征处理系统
        self.pca = self._init_pca()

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

    def _init_pca(self):
        """用高质量模板数据初始化PCA"""
        all_embs = np.vstack(list(self.templates.values()))
        pca = PCA(n_components=self.pca_components, whiten=True)
        pca.fit(all_embs)
        print(f"PCA初始化完成 - 解释方差: {np.sum(pca.explained_variance_ratio_):.2f}")
        return pca

    def _apply_frame_conflict_penalties(self, tracklets, tracklet_votes):
        """
        应用帧冲突惩罚机制
        :param tracklets: 所有tracklet列表
        :param tracklet_votes: 每个tracklet的投票结果字典 {tracklet_idx: {name: score}}
        :return: 应用惩罚后的投票结果
        """
        frame_to_tracklets = defaultdict(list)
        for track_idx, track in enumerate(tracklets):
            for frame_idx, _, _ in track:
                frame_to_tracklets[frame_idx].append(track_idx)

        for frame_idx, track_indices in frame_to_tracklets.items():
            if len(track_indices) < 2:
                continue

            frame_labels = {}
            for tid in track_indices:
                if tid in tracklet_votes and tracklet_votes[tid]:
                    top_label = max(tracklet_votes[tid].items(), key=lambda x: x[1])[0]
                    frame_labels[tid] = top_label

            label_counts = Counter(frame_labels.values())
            conflicting_labels = {label for label, count in label_counts.items() if count > 1}

            for tid, label in frame_labels.items():
                if label in conflicting_labels:
                    original_score = tracklet_votes[tid][label]
                    tracklet_votes[tid][label] *= self.frame_conflict_penalty
                    print(f"帧 {frame_idx}: 对tracklet {tid} 的标签 '{label}' 应用冲突惩罚 "
                          f"{original_score:.2f} -> {tracklet_votes[tid][label]:.2f}")

        return tracklet_votes

    def _enhanced_face_detection(self, frame):
        """增强版人脸检测"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dets = self.detector(gray, 1)

        all_boxes = []
        for det in dets:
            shape = self.landmark_predictor(gray, det)
            points = [(p.x, p.y) for p in shape.parts()]

            x = min(p[0] for p in points)
            y = min(p[1] for p in points)
            w = max(p[0] for p in points) - x
            h = max(p[1] for p in points) - y

            all_boxes.append([x, y, x + w, y + h])

        return self._nms_boxes(all_boxes)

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
        """带自适应增强和质量检查的特征提取"""
        try:
            img_np = np.array(face_img)
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

            # 质量过滤
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
            if sharpness < self.sharpness_threshold:
                print(f"⚠️ 丢弃低质量人脸 (清晰度: {sharpness:.1f})")
                return None

            h, w = gray.shape
            if h < self.min_face_size or w < self.min_face_size:
                print(f"⚠️ 丢弃小尺寸人脸 ({w}x{h})")
                return None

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
                            print(f"图片 {os.path.basename(img_path)}: 检测到 {len(boxes)} 人脸")
                    except Exception as e:
                        print(f"处理图片 {img_path} 失败: {str(e)}")

                    pbar.update(1)

            tracklets = self._generate_enhanced_tracklets(frame_data, max_gap=10)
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

            results = self._postprocess_tracks(results, fps=1)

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
        """增强的轨迹生成算法"""
        all_data = []
        for frame_idx, (boxes, embeddings) in frame_data.items():
            all_data.extend(zip([frame_idx] * len(boxes), boxes, embeddings))

        if len(all_data) < self.min_track_length:
            return []

        X = np.array([d[2] for d in all_data])
        X_pca = self.pca.transform(X)

        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric='cosine',
            linkage='average',
            distance_threshold=self.cluster_threshold
        ).fit(X_pca)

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
                if gap <= max_gap:
                    current.append(track[i])
                else:
                    if len(current) >= self.min_track_length:
                        sub_tracks.append(current)
                    current = [track[i]]

            if len(current) >= self.min_track_length:
                sub_tracks.append(current)

            final_tracks.extend(sub_tracks)

        return final_tracks

    def _postprocess_tracks(self, tracks, fps):
        """轨迹后处理（合并相邻轨迹）"""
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
                gap = (first_frame - last_frame) / fps

                if gap <= self.merge_threshold:
                    current['frames'].extend(track['frames'])
                    current['bboxes'].extend(track['bboxes'])
                    current['track_length'] += track['track_length']
                    current['time_span'] += track['time_span']
                else:
                    merged.append(current)
                    current = track
            merged.append(current)

        return merged


if __name__ == "__main__":
    # 配置参数
    config = {
        "template_dir": r"F:\论文\my_sci\sci01\code\Step4_images_annotation",
        "image_dir": r"F:\论文\my_sci\sci01\code\datasets\images",
        "output_json": "./enhanced_tracking_results.json",
        "max_images": 5000
    }

    # 可调参数（全部提取到此处）
    tracking_params = {
        "detection_threshold": 0.7,      # 人脸检测阈值
        "min_track_length": 3,           # 最小轨迹长度
        "max_gap_seconds": 3,            # 轨迹中断最大允许时间（秒）
        "cluster_threshold": 0.35,       # 聚类相似度阈值
        "frame_conflict_penalty": 0.5,    # 帧冲突惩罚系数
        "min_valid_samples": 10,          # 模板最小有效样本数
        "norm_lower_bound": 0.5,          # 特征向量范数下限
        "norm_upper_bound": 1.5,          # 特征向量范数上限
        "sharpness_threshold": 60,        # 人脸清晰度阈值
        "min_face_size": 40,              # 最小人脸尺寸（像素）
        "margin": 0.15,                   # 人脸裁剪边缘扩展比例
        "pca_components": 50,             # PCA降维维度
        "sim_threshold": 0.4,             # 相似度匹配阈值
        "vote_threshold_ratio": 0.5,      # 投票得分比例阈值
        "merge_threshold": 2.0            # 轨迹合并时间阈值（秒）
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