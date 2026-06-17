import sys
from pathlib import Path
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent.parent))
from eval.dataset import load_queries, extract_ground_truth_frames
from eval.metrics import keyword_match

class YOLOWorldEvaluator:
    def __init__(self, device="cuda"):
        print("Loading YOLO-World model...")
        from ultralytics import YOLOWorld
        self.model = YOLOWorld("yolov8s-world.pt").to(device)

    def set_prompts(self, text_prompts):
        self.model.set_classes(text_prompts)

    def evaluate_batch(self, image_paths, conf_threshold=0.1):
        if not image_paths: return False
        # Explicit batch size to utilize GPU
        results = self.model(image_paths, batch=64, verbose=False)
        for r in results:
            for box in r.boxes:
                if float(box.conf[0]) >= conf_threshold:
                    return True
        return False

class YOLOv8Evaluator:
    def __init__(self, device="cuda"):
        print("Loading standard YOLOv8 model (COCO classes)...")
        from ultralytics import YOLO
        self.model = YOLO("yolov8s.pt").to(device)
        self.classes = self.model.names

    def evaluate_batch(self, image_paths, text_prompts, conf_threshold=0.1):
        if not image_paths: return False
        
        target_indices = []
        for prompt in text_prompts:
            for idx, name in self.classes.items():
                if keyword_match(prompt, name):
                    target_indices.append(idx)
                    
        if not target_indices: return False
        
        results = self.model(image_paths, batch=64, verbose=False)
        for r in results:
            for box in r.boxes:
                if float(box.conf[0]) >= conf_threshold and int(box.cls[0]) in target_indices:
                    return True
        return False

def main():
    queries = load_queries(categories=["attributes_object"])
    total_eval = len(queries)
    print(f"Comparing YOLO-World vs standard YOLOv8 on {total_eval} queries...")

    # Load local translation cache
    import json
    import sys
    current_dir = Path(__file__).parent
    cache_path = current_dir / "translation_cache.json"
    
    translation_cache = {}
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            translation_cache = json.load(f)
        print(f"Loaded {len(translation_cache)} pre-translated entities from cache.")
    else:
        print(f"ERROR: Could not find translation cache at {cache_path}!")
        print("Please run: uv run python src/eval/object_detection/translate_entities.py")
        sys.exit(1)
        
    if len(translation_cache) == 0:
        print("ERROR: Cache is empty. Please run the translate script again.")
        sys.exit(1)

    world_eval = YOLOWorldEvaluator()
    v8_eval = YOLOv8Evaluator()

    world_hits = 0
    v8_hits = 0
    total = 0

    for q in tqdm(queries[:total_eval], desc="Comparing OD"):
        query_text = q["query_text"]
        entities = q.get("metadata", {}).get("entities", [query_text])
        if not entities: continue
        
        # Use pre-translated entities, fallback to original string if missing
        english_entities = [translation_cache.get(e, e) for e in entities]
            
        # Set classes once per query
        world_eval.set_prompts(english_entities)
            
        world_found = False
        v8_found = False
        
        for interval in q["ground_truth"]["acceptable_intervals"]:
            frames = extract_ground_truth_frames(interval["video_id"], interval["start_ms"], interval["end_ms"])
            if not frames: continue
            
            # FRAME SAMPLING: Process max 20 evenly spaced frames per interval
            if len(frames) > 20:
                step = len(frames) / 20
                frames = [frames[int(i * step)] for i in range(20)]
                
            frame_paths = [str(p) for p in frames]
            
            if not world_found and world_eval.evaluate_batch(frame_paths): world_found = True
            if not v8_found and v8_eval.evaluate_batch(frame_paths, english_entities): v8_found = True
                
            if world_found and v8_found: break
                
        if world_found: world_hits += 1
        if v8_found: v8_hits += 1
        total += 1

    print("\n" + "="*50)
    print("OBJECT DETECTION MODEL COMPARISON RESULTS (Recall @ GT) - FULLY OPTIMIZED")
    print("="*50)
    if total > 0:
        print(f"YOLO-World (Open Vocab): {world_hits}/{total} ({(world_hits/total)*100:.2f}%)")
        print(f"YOLOv8s (COCO only)    : {v8_hits}/{total} ({(v8_hits/total)*100:.2f}%)")
    print("="*50)

if __name__ == "__main__":
    main()

