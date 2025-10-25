import os
import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.neighbors import KNeighborsClassifier
from facenet_pytorch import InceptionResnetV1
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet
import json
from tqdm import tqdm
from sklearn.preprocessing import normalize

# 加载Real-ESRGAN模型
def load_real_esrgan_model(model_path, device='cpu'):
    try:
        if not os.path.exists(model_path):
            print(f"模型文件不存在: {model_path}")
            print("请确保已下载Real-ESRGAN模型文件")
            return None

        if 'cuda' in device.type:
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
            upsampler = RealESRGANer(
                scale=4,
                model_path=model_path,
                model=model,
                tile=0,
                tile_pad=10,
                pre_pad=0,
                half=True
            )
        else:
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
            upsampler = RealESRGANer(
                scale=4,
                model_path=model_path,
                model=model,
                tile=0,
                tile_pad=10,
                pre_pad=0,
                half=False
            )

        return upsampler

    except Exception as e:
        print(f"加载模型失败: {e}")
        print("请确保已安装Real-ESRGAN库: pip install realesrgan")
        return None

# 超分辨率增强图片
def enhance_image(image_path, model, device='cpu'):
    try:
        img = Image.open(image_path).convert('RGB')
        img_np = np.array(img)
        output, _ = model.enhance(img_np, outscale=4)
        enhanced_img = Image.fromarray(output)
        return enhanced_img
    except Exception as e:
        print(f"处理图像失败: {e}")
        return None

# 加载模板系统
def load_templates_with_quality_check(template_dir, min_valid_samples=10, norm_lower_bound=0.5, norm_upper_bound=1.5):
    templates = {}
    for file in os.listdir(template_dir):
        if file.endswith('.npy'):
            try:
                actor = os.path.splitext(file)[0]
                data = np.load(os.path.join(template_dir, file))
                norms = np.linalg.norm(data, axis=1)
                valid_mask = (norms > norm_lower_bound) & (norms < norm_upper_bound)
                filtered = data[valid_mask]
                if len(filtered) < min_valid_samples:
                    print(f"⚠️ 模板 {actor} 有效样本不足: {len(filtered)}")
                    continue
                templates[actor] = normalize(filtered)
                print(f"✅ 加载 {actor}: {len(filtered)}个样本 (原始{len(data)})")
            except Exception as e:
                print(f"加载模板 {file} 失败: {str(e)}")
    return templates

# 特征提取
def extract_embedding(face_img, device='cpu'):
    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
    try:
        img_np = np.array(face_img)
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        if h < 30 or w < 30:
            return None
        gray_eq = cv2.equalizeHist(gray)
        img_eq = cv2.merge([gray_eq, gray_eq, gray_eq])
        face_img_eq = Image.fromarray(img_eq)
        face_resized = face_img_eq.resize((160, 160))
        img_np = np.array(face_resized).astype(np.float32) / 255.0
        img_np = (img_np - img_np.mean()) / (img_np.std() + 1e-6)
        img_np = np.transpose(img_np, (2, 0, 1))
        face_tensor = torch.tensor(img_np, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            embedding = resnet(face_tensor).cpu().numpy()[0]
        return embedding / np.linalg.norm(embedding)
    except Exception as e:
        print(f"特征提取失败: {str(e)}")
        return None

# 训练KNN模型
def train_knn(templates):
    X = []
    y = []
    for actor, embeddings in templates.items():
        X.extend(embeddings)
        y.extend([actor] * len(embeddings))
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X, y)
    return knn

# 删除super_resolution文件夹中的所有图片
def delete_super_resolution_images(sr_folder):
    if os.path.exists(sr_folder):
        for file in os.listdir(sr_folder):
            file_path = os.path.join(sr_folder, file)
            if os.path.isfile(file_path):
                os.remove(file_path)

# 主函数
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 超分辨率模型路径
    model_path = "RealESRGAN_x4plus.pth"
    upsampler = load_real_esrgan_model(model_path, device)
    if upsampler is None:
        print("无法加载超分辨率模型，程序退出。")
        return

    # 模板目录
    template_dir = r"F:\论文\my_sci\sci01\code\Step5_experiments\template_faces\faces300"
    templates = load_templates_with_quality_check(template_dir)

    # 训练KNN模型
    knn = train_knn(templates)

    # 处理unknown文件夹下的图片
    unknown_folder = 'unknown'
    sr_folder = os.path.join(unknown_folder, 'super_resolution')
    if not os.path.exists(sr_folder):
        os.makedirs(sr_folder)

    # 删除super_resolution文件夹中的所有图片
    delete_super_resolution_images(sr_folder)

    unknown_images = [os.path.join(unknown_folder, f) for f in os.listdir(unknown_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    correct = 0
    total = 0
    for img_path in tqdm(unknown_images, desc="处理进度"):
        # 超分辨率增强
        enhanced_img = enhance_image(img_path, upsampler, device)
        if enhanced_img is None:
            continue

        # 保存增强后的图片
        file_name = os.path.basename(img_path)
        sr_img_path = os.path.join(sr_folder, file_name)
        enhanced_img.save(sr_img_path)

        # 特征提取
        embedding = extract_embedding(enhanced_img, device)
        if embedding is None:
            continue

        # 使用KNN进行预测
        prediction = knn.predict([embedding])[0]

        # 这里假设真实标签可以从文件名中提取，需要根据实际情况修改
        # 示例：文件名中包含真实标签的信息
        true_label = "unknown"  # 请根据实际情况修改获取真实标签的逻辑
        if prediction == true_label:
            correct += 1
        total += 1

    # 计算准确率
    if total > 0:
        precision = correct / total
        print(f"准确率: {precision * 100:.2f}%")
    else:
        print("没有有效的图片进行处理。")

if __name__ == "__main__":
    main()