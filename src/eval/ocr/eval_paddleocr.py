import sys
from pathlib import Path
import argparse
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent.parent))
from eval.dataset import load_queries, extract_ground_truth_frames
from eval.metrics import keyword_match

class PaddleOCREvaluator:
    def __init__(self, device="cuda"):
        self.device = device
        print("Loading PaddleOCR model...")
        try:
            from paddleocr import PaddleOCR
            self.ocr = PaddleOCR(use_angle_cls=True, lang="vi", use_gpu=(device=="cuda"), show_log=False)
            self.is_loaded = True
        except ImportError:
            print("paddleocr not installed.")
            self.is_loaded = False
        except Exception as e:
            print(f"Error loading PaddleOCR: {e}")
            self.is_loaded = False

    def evaluate(self, image_path):
        if not self.is_loaded:
            return ""
        
        result = self.ocr.ocr(str(image_path), cls=True)
        if not result or not result[0]:
            return ""
            
        # Lấy tất cả text kết quả
        texts = [line[1][0] for line in result[0]]
        return " ".join(texts)

def main():
    parser = argparse.ArgumentParser(description="Evaluate PaddleOCR Model")
    args = parser.parse_args()

    categories_to_eval = ["ocr"]
    queries = load_queries(categories=categories_to_eval)
    print(f"Found {len(queries)} queries for {categories_to_eval}")

    evaluator = PaddleOCREvaluator()

    total_eval = min(30, len(queries))
    hits = 0
    total = 0

    for q in tqdm(queries[:total_eval], desc="Evaluating PaddleOCR"):
        query_text = q["query_text"]
        
        # Trong dataset, query_text OCR thường chứa đoạn trích dẫn như:
        # "Chữ HTV7 HD và mốc thời gian 18:29:57"
        # Ta cần tách các entities cụ thể (HTV7 HD, 18:29:57)
        entities = q.get("metadata", {}).get("entities", [query_text])
        
        gt_intervals = q["ground_truth"]["acceptable_intervals"]
        found_in_query = False
        
        for interval in gt_intervals:
            frames = extract_ground_truth_frames(interval["video_id"], interval["start_ms"], interval["end_ms"])
            for frame_path in frames:
                result_text = evaluator.evaluate(frame_path)
                
                # Kiểm tra xem có entity nào xuất hiện trong text OCR không
                match = any(keyword_match(entity, result_text) for entity in entities)
                if match:
                    found_in_query = True
                    break
            
            if found_in_query:
                break
                
        if found_in_query:
            hits += 1
        total += 1

    if total > 0:
        print(f"PaddleOCR Recall@GT: {hits}/{total} ({hits/total*100:.2f}%)")

if __name__ == "__main__":
    main()
