import os
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from facenet_pytorch import InceptionResnetV1
from sklearn.preprocessing import normalize


class FaceNetTemplateGenerator:
    def __init__(
            self,
            faces_dir,
            output_dir=".",
            min_samples=10,
            norm_lower=0.7,
            norm_upper=1.3,
            image_size=160,
            device=None
    ):
        self.faces_dir = faces_dir
        self.output_dir = output_dir
        self.min_samples = min_samples
        self.norm_lower = norm_lower
        self.norm_upper = norm_upper
        self.image_size = image_size

        # Setup device
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        # Initialize FaceNet model (for 512D embeddings)
        self.resnet = InceptionResnetV1(
            pretrained='vggface2',
            classify=False
        ).eval().to(self.device)

        # Create output directory if needed
        os.makedirs(self.output_dir, exist_ok=True)

    def _get_embedding(self, image_path):
        """Extract 512D FaceNet embedding from pre-cropped face image"""
        try:
            img = Image.open(image_path).convert('RGB')

            # Convert to tensor and normalize
            img_tensor = self._preprocess_image(img)
            if img_tensor is None:
                return None

            # Extract embedding
            with torch.no_grad():
                embedding = self.resnet(img_tensor.to(self.device)).cpu().numpy()[0]

            # Normalize to unit vector
            return embedding / np.linalg.norm(embedding)

        except Exception as e:
            print(f"Error processing {image_path}: {str(e)}")
            return None

    def _preprocess_image(self, img):
        """Preprocess image for FaceNet input"""
        try:
            # Resize and convert to tensor
            img_resized = img.resize((self.image_size, self.image_size))
            img_array = np.array(img_resized).astype(np.float32) / 255.0

            # Normalize (using FaceNet's expected normalization)
            img_array = (img_array - 0.5) / 0.5
            img_array = np.transpose(img_array, (2, 0, 1))

            return torch.tensor(img_array).unsqueeze(0)
        except Exception as e:
            print(f"Preprocessing failed: {str(e)}")
            return None

    def _filter_embeddings(self, embeddings):
        """Filter embeddings by norm quality"""
        norms = np.linalg.norm(embeddings, axis=1)
        valid_mask = (norms > self.norm_lower) & (norms < self.norm_upper)
        return embeddings[valid_mask]

    def generate_templates(self):
        """Generate .npy templates for all individuals"""
        person_ids = [d for d in os.listdir(self.faces_dir)
                      if os.path.isdir(os.path.join(self.faces_dir, d))]

        print(f"Found {len(person_ids)} persons to process")

        for person_id in person_ids:
            person_dir = os.path.join(self.faces_dir, person_id)
            image_files = [f for f in os.listdir(person_dir)
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

            if not image_files:
                print(f"⚠️ No images found for {person_id}")
                continue

            print(f"\nProcessing {person_id} ({len(image_files)} images)")

            # Extract all embeddings
            embeddings = []
            for img_file in tqdm(image_files, desc="Extracting features"):
                img_path = os.path.join(person_dir, img_file)
                emb = self._get_embedding(img_path)
                if emb is not None:
                    embeddings.append(emb)

            if len(embeddings) < self.min_samples:
                print(f"⚠️ Insufficient samples for {person_id}: {len(embeddings)}")
                continue

            # Convert to numpy array and filter
            embeddings = np.array(embeddings)
            filtered = self._filter_embeddings(embeddings)

            if len(filtered) < self.min_samples:
                print(f"⚠️ After filtering, insufficient samples for {person_id}: {len(filtered)}")
                continue

            # Normalize and save
            normalized = normalize(filtered)
            output_path = os.path.join(self.output_dir, f"{person_id}.npy")
            np.save(output_path, normalized)
            print(f"✅ Saved {person_id}.npy with {len(filtered)} embeddings (512D)")

        print("\nTemplate generation completed!")


if __name__ == "__main__":
    # Configuration
    config = {
        "faces_dir": r"F:\论文\my_sci\sci01\code\Step5_experiments\template_faces\faces400",
        "output_dir": r"F:\论文\my_sci\sci01\code\Step5_experiments\template_faces\faces400",  # Current directory"."
        "min_samples": 10,  # Minimum samples per person
        "norm_lower": 0.7,  # Lower bound for embedding norm
        "norm_upper": 1.3,  # Upper bound for embedding norm
    }

    # Initialize and run
    generator = FaceNetTemplateGenerator(**config)
    generator.generate_templates()