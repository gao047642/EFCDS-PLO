import os
import csv
import numpy as np
from facenet_pytorch import InceptionResnetV1
import torch
from PIL import Image
import torchvision.transforms as transforms

# 初始化FaceNet模型
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# 图像预处理
transform = transforms.Compose([
    transforms.Resize(160),  # FaceNet输入尺寸
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])


def extract_features(image_path):
    """提取单张图像的512维特征"""
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        embedding = resnet(img_tensor)
    return embedding.cpu().numpy().flatten()


def process_faces(root_dir, output_csv):
    """处理所有子文件夹中的人脸图像"""
    # 准备CSV文件
    with open(output_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        # 写入表头: 文件名, 标签, 特征向量(512维)
        header = ['filename', 'label'] + [f'feature_{i}' for i in range(512)]
        writer.writerow(header)

        # 遍历每个子文件夹(标签)
        for label in os.listdir(root_dir):
            label_dir = os.path.join(root_dir, label)
            if not os.path.isdir(label_dir):
                continue

            # 处理该标签下的所有人脸图像
            for filename in os.listdir(label_dir):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(label_dir, filename)
                    try:
                        features = extract_features(img_path)
                        # 写入一行数据
                        row = [filename, label] + features.tolist()
                        writer.writerow(row)
                        print(f"Processed: {label}/{filename}")
                    except Exception as e:
                        print(f"Error processing {img_path}: {str(e)}")


# 使用示例
if __name__ == "__main__":
    faces_dir = r"F:\论文\my_sci\sci01\code\Step1_Face_Feature_Extraction\images\faces"
    output_file = "face_features.csv"

    print("Starting feature extraction...")
    process_faces(faces_dir, output_file)
    print(f"Feature extraction completed. Results saved to {output_file}")