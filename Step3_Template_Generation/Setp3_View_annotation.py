import cv2
import json
import tkinter as tk
from PIL import Image, ImageTk

VIDEO_PATH = r"F:\论文\my_sci\sci01\Friends.S01E22.The.One.With.The.Ick.Factor.mp4"
JSON_PATH = r"enhanced_tracking_results.json"

# 加载 JSON 并构建 frame_id -> [(box, label), ...] 映射
with open(JSON_PATH, "r", encoding="utf-8") as f:
    tracklets = json.load(f)

frame_to_faces = {}
for track in tracklets:
    label = track.get("label", "unknown")
    for frame_id, box in zip(track["frames"], track["bboxes"]):
        frame_id = int(frame_id)
        if frame_id not in frame_to_faces:
            frame_to_faces[frame_id] = []
        frame_to_faces[frame_id].append((box, label))

# 排好序的帧号列表，作为导航索引
sorted_frames = sorted(frame_to_faces.keys())

# 打开视频
cap = cv2.VideoCapture(VIDEO_PATH)

# Tkinter GUI
class AnnotatedFrameViewer:
    def __init__(self, root):
        self.root = root
        self.root.title("标注结果查看器")

        self.frame_list = sorted_frames
        self.current_index = 0  # 当前帧索引（不是帧号）

        self.label = tk.Label(self.root)
        self.label.pack()

        btn_frame = tk.Frame(self.root)
        btn_frame.pack()

        self.prev_btn = tk.Button(btn_frame, text="上一张", command=self.prev_frame)
        self.prev_btn.grid(row=0, column=0, padx=10)

        self.next_btn = tk.Button(btn_frame, text="下一张", command=self.next_frame)
        self.next_btn.grid(row=0, column=1, padx=10)

        self.show_current_frame()

    def show_current_frame(self):
        if not (0 <= self.current_index < len(self.frame_list)):
            return

        frame_id = self.frame_list[self.current_index]
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ret, frame = cap.read()
        if not ret:
            print(f"无法读取帧 {frame_id}")
            return

        faces = frame_to_faces.get(frame_id, [])
        for (box, label) in faces:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img_pil)

        self.label.imgtk = imgtk
        self.label.config(image=imgtk)
        self.root.title(f"帧号: {frame_id} （第 {self.current_index + 1}/{len(self.frame_list)} 张）")

    def prev_frame(self):
        if self.current_index > 0:
            self.current_index -= 1
            self.show_current_frame()

    def next_frame(self):
        if self.current_index < len(self.frame_list) - 1:
            self.current_index += 1
            self.show_current_frame()


# 启动 GUI
root = tk.Tk()
viewer = AnnotatedFrameViewer(root)
root.mainloop()

cap.release()
