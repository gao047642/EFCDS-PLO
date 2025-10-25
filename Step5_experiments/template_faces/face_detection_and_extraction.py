import os
import dlib
import cv2
import numpy as np
from tqdm import tqdm

# 设置路径
input_folder = r"F:\论文\my_sci\sci01\code\datasets\images"
output_folder = r"F:\论文\my_sci\sci01\code\Step5_experiments\template_faces\faces600"
model_path = r"dlib_face_recognition_resnet_model_v1.dat"

# 创建输出目录
os.makedirs(output_folder, exist_ok=True)
print(f"输出文件夹: {output_folder}")

if len(os.listdir(output_folder)) > 0:
    print(f"警告: 输出文件夹不为空，已包含 {len(os.listdir(output_folder))} 个文件")

# 初始化 dlib 模型
detector = dlib.get_frontal_face_detector()
face_rec_model = dlib.face_recognition_model_v1(model_path)

# 获取图像列表
image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
image_files = []

for root, _, files in os.walk(input_folder):
    for file in files:
        if any(file.lower().endswith(ext) for ext in image_extensions):
            image_files.append(os.path.join(root, file))

print(f"找到 {len(image_files)} 张图像")

# 处理图像
face_count = 0
processed_images = 0

for img_path in tqdm(image_files, desc="处理图像"):
    try:
        # 读取图像（兼容中文路径）
        with open(img_path, 'rb') as f:
            img_data = np.frombuffer(f.read(), np.uint8)
            img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)

        if img is None:
            print(f"无法读取图像: {img_path}")
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        faces = detector(img_rgb)

        face_detected = False
        for i, face in enumerate(faces):
            x, y, w, h = face.left(), face.top(), face.width(), face.height()
            x = max(0, x)
            y = max(0, y)
            w = min(img.shape[1] - x, w)
            h = min(img.shape[0] - y, h)

            if w > 0 and h > 0:
                face_img = img[y:y + h, x:x + w]

                # 生成输出文件名
                base_name = os.path.splitext(os.path.basename(img_path))[0]
                output_name = f"{base_name}_face_{i + 1}.jpg"
                output_path = os.path.join(output_folder, output_name)

                # 使用 imencode 解决中文路径保存失败问题
                success, encoded_img = cv2.imencode(".jpg", face_img)
                if success:
                    with open(output_path, 'wb') as f:
                        f.write(encoded_img.tobytes())
                    face_count += 1
                    face_detected = True
                    if face_count % 100 == 0:
                        print(f"已保存 {face_count} 张人脸图像")
                else:
                    print(f"imencode 失败: {output_path}")

        if face_detected:
            processed_images += 1
            if processed_images % 50 == 0:
                print(f"已处理 {processed_images} 张含有人脸的图像")

    except Exception as e:
        print(f"处理图像 {img_path} 时出错: {e}")

print(f"完成! 共处理了 {processed_images} 张含有人脸的图像")
print(f"共提取了 {face_count} 张人脸图像到 {output_folder}")
print(f"输出文件夹中当前有 {len(os.listdir(output_folder))} 个文件")
