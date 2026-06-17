import sys
from pathlib import Path
import argparse
from tqdm import tqdm

# Thêm src vào sys.path để import thư viện nội bộ
sys.path.append(str(Path(__file__).parent.parent.parent))
from eval.dataset import load_queries, extract_ground_truth_frames

class YOLOWorldEvaluator:
    def __init__(self, device="cuda"):
        self.device = device
        print("Loading YOLO-World model...")
        try:
            from ultralytics import YOLOWorld
            self.model = YOLOWorld("yolov8s-world.pt").to(device)
            self.is_loaded = True
        except ImportError:
            print("ultralytics not installed. Waiting for pip install to finish...")
            self.is_loaded = False

    def evaluate(self, image_path, text_prompts, conf_threshold=0.1):
        if not self.is_loaded:
            return []
            
        # YOLO-World uses classes set dynamically
        self.model.set_classes(text_prompts)
        results = self.model(str(image_path), verbose=False)
        
        detections = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                conf = float(box.conf[0])
                if conf >= conf_threshold:
                    cls_id = int(box.cls[0])
                    label = text_prompts[cls_id]
                    detections.append({"label": label, "confidence": conf})
        return detections

def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO-World Model")
    args = parser.parse_args()

    categories_to_eval = ["attributes_object", "scene_description"]
    queries = load_queries(categories=categories_to_eval)
    print(f"Found {len(queries)} queries for {categories_to_eval}")

    evaluator = YOLOWorldEvaluator()

    total_eval = min(50, len(queries))
    hits = 0
    total = 0

    for q in tqdm(queries[:total_eval], desc="Evaluating YOLO-World"):
        query_text = q["query_text"]
        gt_intervals = q["ground_truth"]["acceptable_intervals"]
        entities = q.get("metadata", {}).get("entities", [query_text])
        
        if not entities:
            continue
            
        found_in_query = False
        
        for interval in gt_intervals:
            frames = extract_ground_truth_frames(interval["video_id"], interval["start_ms"], interval["end_ms"])
            for frame_path in frames:
                results = evaluator.evaluate(frame_path, text_prompts=entities)
                if len(results) > 0:
                    found_in_query = True
                    break # Chỉ cần 1 frame tìm thấy là tính Hit
            if found_in_query:
                break
                
        if found_in_query:
            hits += 1
        total += 1

    if total > 0:
        print(f"YOLO-World Recall@GT: {hits}/{total} ({hits/total*100:.2f}%)")

if __name__ == "__main__":
    main()
