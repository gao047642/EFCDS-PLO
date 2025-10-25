import os
import numpy as np
import torch
import dlib
from PIL import Image
from torchvision import transforms
from facenet_pytorch import InceptionResnetV1

# 初始化设备和模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
detector = dlib.get_frontal_face_detector()

# 图像预处理（Facenet 默认输入是 160x160）
preprocess = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

def get_face_embedding_from_image(image):
    """
    输入：已经裁剪并Resize的PIL人脸图像
    输出：512维特征向量
    """
    try:
        img_tensor = preprocess(image).unsqueeze(0).to(device)
        with torch.no_grad():
            embedding = resnet(img_tensor)[0].cpu().numpy()
        return embedding
    except Exception as e:
        print(f"[错误] 特征提取失败: {e}")
        return None

def detect_single_face(img_path):
    """
    返回检测到的人脸PIL图像（160x160），否则返回None
    """
    try:
        img = Image.open(img_path).convert('RGB')
        img_np = np.array(img)
        dets = detector(img_np, 1)
        if len(dets) != 1:
            print(f"[跳过] {img_path} 检测到 {len(dets)} 张人脸")
            return None
        # 裁剪人脸区域
        d = dets[0]
        face = img.crop((d.left(), d.top(), d.right(), d.bottom()))
        return face
    except Exception as e:
        print(f"[异常] 处理失败 {img_path}: {e}")
        return None

def process_folders(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    for actor_name in os.listdir(input_dir):
        actor_dir = os.path.join(input_dir, actor_name)
        if not os.path.isdir(actor_dir):
            continue

        print(f"\n📁 正在处理人物: {actor_name}")
        embeddings = []

        for img_name in os.listdir(actor_dir):
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                continue
            img_path = os.path.join(actor_dir, img_name)
            face = detect_single_face(img_path)
            if face is not None:
                embedding = get_face_embedding_from_image(face)
                if embedding is not None:
                    embeddings.append(embedding)

        if embeddings:
            output_path = os.path.join(output_dir, f"{actor_name}.npy")
            np.save(output_path, np.array(embeddings))
            print(f"✅ 已保存 {len(embeddings)} 条特征 -> {output_path}")
        else:
            print(f"⚠️ 未找到有效人脸，跳过保存 {actor_name}")

# ========== 主程序入口 ==========

input_dir = r"F:\论文\my_sci\sci01\code\Step3_Template_Generation"
output_dir = r"F:\论文\my_sci\sci01\code\Step3_Template_Generation"

process_folders(input_dir, output_dir)
print("\n🎉 全部完成！")
