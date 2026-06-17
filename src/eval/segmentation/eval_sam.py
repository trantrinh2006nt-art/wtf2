import sys
from pathlib import Path
import argparse
from tqdm import tqdm
import torch
import cv2
import numpy as np

sys.path.append(str(Path(__file__).parent.parent.parent))
from eval.dataset import load_queries, extract_ground_truth_frames

class SAMEvaluator:
    def __init__(self, device="cuda"):
        self.device = device
        print("Loading SAM model...")
        try:
            from segment_anything import sam_model_registry, SamPredictor
            import urllib.request
            
            # Tải weights nếu chưa có
            weight_path = "sam_vit_h_4b8939.pth"
            if not os.path.exists(weight_path):
                print("Downloading SAM weights...")
                urllib.request.urlretrieve("https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth", weight_path)
            
            self.sam = sam_model_registry["vit_h"](checkpoint=weight_path).to(device)
            self.predictor = SamPredictor(self.sam)
            self.is_loaded = True
        except ImportError:
            print("segment_anything not installed.")
            self.is_loaded = False
        except Exception as e:
            print(f"Error loading SAM: {e}")
            self.is_loaded = False

    def evaluate(self, image_path):
        if not self.is_loaded:
            return None
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.predictor.set_image(image)
        
        # Tạo grid points đơn giản để lấy mọi object
        input_point = np.array([[image.shape[1]//2, image.shape[0]//2]])
        input_label = np.array([1])
        
        masks, scores, logits = self.predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            multimask_output=True,
        )
        return masks

def main():
    import os
    parser = argparse.ArgumentParser(description="Evaluate SAM Model")
    args = parser.parse_args()

    categories_to_eval = ["spatial_trajectory", "action_interaction"]
    queries = load_queries(categories=categories_to_eval)
    
    evaluator = SAMEvaluator()
    for q in tqdm(queries[:5], desc="Testing SAM Segmentation"):
        gt_intervals = q["ground_truth"]["acceptable_intervals"]
        for interval in gt_intervals:
            frames = extract_ground_truth_frames(interval["video_id"], interval["start_ms"], interval["end_ms"])
            if frames:
                masks = evaluator.evaluate(frames[0]) # Test 1 frame per interval
                
    print("SAM execution complete.")

if __name__ == "__main__":
    main()
