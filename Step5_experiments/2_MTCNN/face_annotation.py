import os
import cv2
import numpy as np
import torch
import json
from sklearn.cluster import AgglomerativeClustering
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image
from tqdm import tqdm
from sklearn.preprocessing import normalize
from collections import defaultdict, Counter
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt


class RobustFaceTracker:
    def __init__(
            self,
            template_dir,
            detection_threshold=0.7,
            min_track_length=3,
            max_gap_frames=5,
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
            merge_threshold_frames=5,
            enable_multi_scale=False,
            enable_adaptive_hist=False,
            enable_quality_filter=False,
            enable_margin_crop=False
    ):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        self.mtcnn = MTCNN(thresholds=[0.6, 0.7, 0.7], keep_all=True, device=self.device)
        self.detection_threshold = detection_threshold
        self.min_track_length = min_track_length
        self.max_gap_frames = max_gap_frames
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
        self.merge_threshold_frames = merge_threshold_frames
        self.enable_multi_scale = enable_multi_scale
        self.enable_adaptive_hist = enable_adaptive_hist
        self.enable_quality_filter = enable_quality_filter
        self.enable_margin_crop = enable_margin_crop
        self.resnet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
        self.templates = self._load_templates_with_quality_check(template_dir)
        print(f"Loaded templates for: {list(self.templates.keys())}")

    def _load_templates_with_quality_check(self, template_dir):
        templates = {}
        for file in os.listdir(template_dir):
            if file.endswith('.npy'):
                try:
                    actor = os.path.splitext(file)[0]
                    data = np.load(os.path.join(template_dir, file))
                    norms = np.linalg.norm(data, axis=1)
                    valid_mask = (norms > self.norm_lower_bound) & (norms < self.norm_upper_bound)
                    filtered = data[valid_mask]
                    if len(filtered) < self.min_valid_samples:
                        print(f"⚠️ Template {actor} has insufficient valid samples: {len(filtered)}")
                        continue
                    templates[actor] = normalize(filtered)
                    print(f"✅ Loaded {actor}: {len(filtered)} samples (original {len(data)})")
                except Exception as e:
                    print(f"Failed to load template {file}: {str(e)}")
        return templates

    def _apply_frame_conflict_penalties(self, tracklets, tracklet_votes):
        def _calculate_iou(box1, box2):
            x1_min, y1_min, x1_max, y1_max = box1
            x2_min, y2_min, x2_max, y2_max = box2
            inter_x1 = max(x1_min, x2_min)
            inter_y1 = max(y1_min, y2_min)
            inter_x2 = min(x1_max, x2_max)
            inter_y2 = min(y1_max, y2_max)
            inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
            if inter_area == 0:
                return 0.0
            area1 = (x1_max - x1_min) * (y1_max - y1_min)
            area2 = (x2_max - x2_min) * (y2_max - y2_min)
            union_area = area1 + area2 - inter_area
            return inter_area / union_area

        frame_to_tracklets = defaultdict(list)
        for track_idx, track in enumerate(tracklets):
            for frame_idx, box, _ in track:
                if track_idx in tracklet_votes:
                    top_label = max(tracklet_votes[track_idx].items(), key=lambda x: x[1])[0]
                    frame_to_tracklets[frame_idx].append((track_idx, box, top_label))

        for frame_idx, track_data in frame_to_tracklets.items():
            if len(track_data) < 2:
                continue
            for i in range(len(track_data)):
                for j in range(i + 1, len(track_data)):
                    tid_i, box_i, label_i = track_data[i]
                    tid_j, box_j, label_j = track_data[j]
                    if _calculate_iou(box_i, box_j) > 0.3 and label_i == label_j:
                        for tid in [tid_i, tid_j]:
                            if tid in tracklet_votes and label_i in tracklet_votes[tid]:
                                original_score = tracklet_votes[tid][label_i]
                                tracklet_votes[tid][label_i] *= self.frame_conflict_penalty
                                print(
                                    f"Frame conflict penalty: frame={frame_idx}, "
                                    f"tracklets=({tid_i},{tid_j}), "
                                    f"label='{label_i}', "
                                    f"score={original_score:.2f}->{tracklet_votes[tid][label_i]:.2f}"
                                )
        return tracklet_votes

    def _enhanced_face_detection(self, frame):
        try:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            boxes, probs = self.mtcnn.detect(pil_img)
            valid_boxes = []
            if boxes is not None:
                for box, prob in zip(boxes, probs):
                    if prob > self.detection_threshold:
                        x1, y1, x2, y2 = map(int, box)
                        valid_boxes.append([x1, y1, x2, y2])
            return valid_boxes
        except Exception as e:
            print(f"MTCNN detection failed: {str(e)}")
            return []

    def _nms_boxes(self, boxes, threshold=0.5):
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
        if not self.enable_margin_crop:
            x1, y1, x2, y2 = box
            h, w = frame.shape[:2]
            x1 = max(0, min(x1, w))
            y1 = max(0, min(y1, h))
            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))
            if x2 <= x1 or y2 <= y1:
                return None
            face = frame[y1:y2, x1:x2]
            return Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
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
        if face.size == 0:
            return None
        return Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))

    def _get_embedding(self, face_img):
        try:
            img_np = np.array(face_img)
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            if self.enable_quality_filter:
                sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
                if sharpness < self.sharpness_threshold:
                    return None
                h, w = gray.shape
                if h < self.min_face_size or w < self.min_face_size:
                    return None
            if self.enable_adaptive_hist:
                gray_eq = cv2.equalizeHist(gray)
                img_eq = cv2.merge([gray_eq, gray_eq, gray_eq])
                face_img_eq = Image.fromarray(img_eq)
            else:
                face_img_eq = face_img
            if self.enable_multi_scale:
                scales = [0.8, 1.0, 1.2]
                all_embeddings = []
                for scale in scales:
                    new_size = (int(face_img_eq.width * scale), int(face_img_eq.height * scale))
                    face_img_scaled = face_img_eq.resize(new_size)
                    face_tensor = self._preprocess_face(face_img_scaled)
                    if face_tensor is not None:
                        with torch.no_grad():
                            embedding = self.resnet(face_tensor.to(self.device)).cpu().numpy()[0]
                        all_embeddings.append(embedding / np.linalg.norm(embedding))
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
            print(f"Embedding extraction failed: {str(e)}")
            return None

    def _preprocess_face(self, face_img):
        try:
            face_resized = face_img.resize((160, 160))
            img_np = np.array(face_resized).astype(np.float32) / 255.0
            img_np = (img_np - img_np.mean()) / (img_np.std() + 1e-6)
            img_np = np.transpose(img_np, (2, 0, 1))
            return torch.tensor(img_np, dtype=torch.float32).unsqueeze(0)
        except Exception as e:
            print(f"Preprocessing failed: {str(e)}")
            return None

    def process_images(self, image_dir, output_json, max_images=2000):
        try:
            image_files = []
            for root, dirs, files in os.walk(image_dir):
                for file in files:
                    if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        image_files.append(os.path.join(root, file))
            if not image_files:
                raise ValueError(f"No image files found in directory: {image_dir}")
            image_files = image_files[:max_images]
            frame_data = {}
            with tqdm(total=len(image_files), desc="Processing Progress") as pbar:
                for idx, img_path in enumerate(image_files):
                    try:
                        pil_img = Image.open(img_path)
                        frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                        boxes, embeddings = self.extract_embeddings(frame)
                        if boxes:
                            frame_data[idx] = (boxes, embeddings)
                    except Exception as e:
                        print(f"Failed to process image {img_path}: {str(e)}")
                    pbar.update(1)
            tracklets = self._generate_enhanced_tracklets(frame_data, max_gap=self.max_gap_frames)
            print(f"Generated {len(tracklets)} valid tracks")
            all_votes = {}
            for track_idx, track in enumerate(tracklets):
                all_votes[track_idx] = self._collect_tracklet_votes(track)
            all_votes = self._apply_frame_conflict_penalties(tracklets, all_votes)
            results = []
            for track_idx, track in enumerate(tracklets):
                label = self._determine_final_label(all_votes[track_idx], track)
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
            return results
        except Exception as e:
            print(f"Image processing failed: {str(e)}")
            return []

    def _collect_tracklet_votes(self, tracklet):
        votes = defaultdict(float)
        embeddings = [item[2] for item in tracklet]
        for emb in embeddings:
            for name, templates in self.templates.items():
                sim = np.max(np.dot(templates, emb))
                votes[name] += sim
        return votes

    def _determine_final_label(self, votes, track):
        if not votes:
            return 'unknown'
        max_score = max(votes.values()) if votes else 0
        if max_score == 0:
            return 'unknown'
        frames = [item[0] for item in track]
        continuity_weight = self._calculate_continuity_weight(frames)
        normalized_scores = {k: v * continuity_weight / max_score for k, v in votes.items()}
        best_label, best_score = max(normalized_scores.items(), key=lambda x: x[1])
        vote_threshold = self.vote_threshold_ratio * len(track)
        if best_score >= self.sim_threshold and votes[best_label] >= vote_threshold:
            return best_label
        return 'unknown'

    def _calculate_continuity_weight(self, frames):
        if len(frames) < 2:
            return 1.0
        gaps = [frames[i + 1] - frames[i] for i in range(len(frames) - 1)]
        avg_gap = np.mean(gaps)
        if avg_gap <= self.max_gap_frames:
            return 1.0 + (self.max_gap_frames - avg_gap) / self.max_gap_frames
        return 1.0

    def _generate_enhanced_tracklets(self, frame_data, max_gap):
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
                if gap <= max_gap:
                    if self._check_box_consistency(current[-1][1], track[i][1]):
                        current.append(track[i])
                    else:
                        if len(current) >= self.min_track_length:
                            sub_tracks.append(current)
                        current = [track[i]]
                else:
                    if len(current) >= self.min_track_length:
                        sub_tracks.append(current)
                    current = [track[i]]
            if len(current) >= self.min_track_length:
                sub_tracks.append(current)
            final_tracks.extend(sub_tracks)
        return final_tracks

    def _check_box_consistency(self, box1, box2):
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        center_x1 = (x1_1 + x2_1) / 2
        center_y1 = (y1_1 + y2_1) / 2
        center_x2 = (x1_2 + x2_2) / 2
        center_y2 = (y1_2 + y2_2) / 2
        distance = np.sqrt((center_x2 - center_x1) ** 2 + (center_y2 - center_y1) ** 2)
        max_distance = max(x2_1 - x1_1, y2_1 - y1_1) * 0.5
        return distance <= max_distance

    def _postprocess_tracks(self, tracks):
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
                gap_frames = first_frame - last_frame
                if gap_frames <= self.merge_threshold_frames:
                    if self._check_box_consistency(current['bboxes'][-1], track['bboxes'][0]):
                        current['frames'].extend(track['frames'])
                        current['bboxes'].extend(track['bboxes'])
                        current['track_length'] += track['track_length']
                        current['time_span'] += track['time_span']
                    else:
                        merged.append(current)
                        current = track
                else:
                    merged.append(current)
                    current = track
            merged.append(current)
        return merged


if __name__ == "__main__":
    config = {
        "template_dir": "../face_template",
        "image_dir": "../datasets/images",
        "output_json": "./enhanced_tracking_results.json",
        "max_images": 5000
    }
    tracking_params = {
        "detection_threshold": 0.7,
        "min_track_length": 3,
        "max_gap_frames": 3,
        "cluster_threshold": 0.35,
        "frame_conflict_penalty": 0.5,
        "min_valid_samples": 10,
        "norm_lower_bound": 0.5,
        "norm_upper_bound": 1.5,
        "sharpness_threshold": 40,
        "min_face_size": 30,
        "margin": 0.15,
        "sim_threshold": 0.3,
        "vote_threshold_ratio": 0.4,
        "merge_threshold_frames": 2,
        "enable_multi_scale": False,
        "enable_adaptive_hist": False,
        "enable_quality_filter": False,
        "enable_margin_crop": False
    }
    tracker = RobustFaceTracker(
        template_dir=config["template_dir"],
        **tracking_params
    )
    results = tracker.process_images(
        config["image_dir"],
        config["output_json"],
        max_images=config["max_images"]
    )