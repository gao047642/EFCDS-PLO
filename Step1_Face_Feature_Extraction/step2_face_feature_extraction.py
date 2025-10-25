import os
import csv
import torch
from PIL import Image
from tqdm import tqdm
from facenet_pytorch import InceptionResnetV1, MTCNN
import pandas as pd

# 设置 LFW 数据路径
lfw_root = r'F:\Datasets\lfw'

# 加载人脸检测器和 FaceNet 模型（512维特征）
device = 'cuda' if torch.cuda.is_available() else 'cpu'
mtcnn = MTCNN(image_size=160, margin=0, device=device)
model = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# 1. 获取前10个照片最多的人名
person_image_counts = {}
for person_name in os.listdir(lfw_root):
    person_path = os.path.join(lfw_root, person_name)
    if os.path.isdir(person_path):
        num_images = len([f for f in os.listdir(person_path) if f.lower().endswith('.jpg')])
        person_image_counts[person_name] = num_images

top_10 = sorted(person_image_counts.items(), key=lambda x: x[1], reverse=True)[:10]
top_10_names = [name for name, _ in top_10]

# 2. 遍历图像并提取特征
data = []

for name in tqdm(top_10_names, desc="Processing top 10 people"):
    person_path = os.path.join(lfw_root, name)
    for img_file in os.listdir(person_path):
        if not img_file.lower().endswith('.jpg'):
            continue
        img_path = os.path.join(person_path, img_file)
        try:
            # 读取图像并检测对齐
            img = Image.open(img_path).convert('RGB')
            face = mtcnn(img)

            if face is not None:
                face = face.unsqueeze(0).to(device)
                with torch.no_grad():
                    embedding = model(face).squeeze().cpu().numpy()
                data.append([img_path, name] + embedding.tolist())
        except Exception as e:
            print(f"跳过图像: {img_path}，错误: {e}")

# 3. 保存为 CSV 文件
columns = ['image_path', 'identity'] + [f'feat_{i}' for i in range(512)]
df = pd.DataFrame(data, columns=columns)
output_csv = 'lfw_top10_facenet_embeddings.csv'
df.to_csv(output_csv, index=False)

print(f"已保存 {len(df)} 条人脸特征到 {output_csv}")
