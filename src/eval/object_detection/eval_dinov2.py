import sys
from pathlib import Path
import argparse
from tqdm import tqdm
import torch
from PIL import Image
import torchvision.transforms as T

sys.path.append(str(Path(__file__).parent.parent.parent))
from eval.dataset import load_queries, extract_ground_truth_frames

class DINOv2Evaluator:
    def __init__(self, device="cuda"):
        self.device = device
        print("Loading DINOv2 model...")
        try:
            self.model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14').to(device)
            self.model.eval()
            self.transform = T.Compose([
                T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop(224),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ])
            self.is_loaded = True
        except Exception as e:
            print(f"Failed to load DINOv2: {e}")
            self.is_loaded = False

    def get_features(self, image_path):
        if not self.is_loaded:
            return None
        img = Image.open(image_path).convert('RGB')
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.model(img_tensor)
        return features

def main():
    parser = argparse.ArgumentParser(description="Evaluate DINOv2 Model")
    args = parser.parse_args()

    categories_to_eval = ["attributes_object", "scene_description", "spatial_trajectory", "action_interaction"]
    queries = load_queries(categories=categories_to_eval)
    print(f"Found {len(queries)} queries for DINOv2")

    evaluator = DINOv2Evaluator()
    total_eval = min(50, len(queries))
    
    print("DINOv2 is a feature extractor. We extract CLS tokens for the GT frames.")
    for q in tqdm(queries[:total_eval], desc="Extracting DINOv2 features"):
        gt_intervals = q["ground_truth"]["acceptable_intervals"]
        for interval in gt_intervals:
            frames = extract_ground_truth_frames(interval["video_id"], interval["start_ms"], interval["end_ms"])
            for frame_path in frames:
                features = evaluator.get_features(frame_path)
                # Tới đây có thể dùng features để so sánh similarity hoặc gộp vào RAG
                
    print("Feature extraction complete.")

if __name__ == "__main__":
    main()
