import os
import torch
from PIL import Image
from tqdm import tqdm
from facenet_pytorch import InceptionResnetV1, MTCNN
import pandas as pd

# 数据集路径
lfw_root = r'F:\Datasets\lfw'  # 你的 LFW 根目录
output_csv = 'lfw_all_facenet_embeddings.csv'

# 初始化模型
device = 'cuda' if torch.cuda.is_available() else 'cpu'
mtcnn = MTCNN(image_size=160, margin=0, device=device)
model = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# 用于保存提取结果
data = []

# 遍历每个人的目录
people = [d for d in os.listdir(lfw_root) if os.path.isdir(os.path.join(lfw_root, d))]
for person_name in tqdm(people, desc="遍历 LFW"):
    person_dir = os.path.join(lfw_root, person_name)
    image_files = [f for f in os.listdir(person_dir) if f.lower().endswith('.jpg')]

    for img_file in image_files:
        img_path = os.path.join(person_dir, img_file)
        try:
            img = Image.open(img_path).convert('RGB')
            face = mtcnn(img)

            if face is not None:
                face = face.unsqueeze(0).to(device)
                with torch.no_grad():
                    embedding = model(face).squeeze().cpu().numpy()
                data.append([img_path, person_name] + embedding.tolist())

        except Exception as e:
            print(f"❌ 跳过图像: {img_path}, 错误: {e}")

# 保存为 CSV
columns = ['image_path', 'identity'] + [f'feat_{i}' for i in range(512)]
df = pd.DataFrame(data, columns=columns)
df.to_csv(output_csv, index=False)

print(f"\n✅ 共提取 {len(df)} 张人脸，保存为：{output_csv}")
