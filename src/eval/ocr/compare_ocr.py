import sys
from pathlib import Path
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent.parent))
from eval.dataset import load_queries, extract_ground_truth_frames
from eval.metrics import keyword_match

class PaddleOCREvaluator:
    def __init__(self, device="cuda"):
        print("Loading PaddleOCR model...")
        from paddleocr import PaddleOCR
        self.ocr = PaddleOCR(use_angle_cls=True, lang="vi", use_gpu=(device=="cuda"), show_log=False)

    def evaluate(self, image_path):
        result = self.ocr.ocr(str(image_path), cls=True)
        if not result or not result[0]: return ""
        return " ".join([line[1][0] for line in result[0]])

class EasyOCREvaluator:
    def __init__(self, device="cuda"):
        print("Loading EasyOCR model...")
        import easyocr
        self.reader = easyocr.Reader(['vi', 'en'], gpu=(device=="cuda"))

    def evaluate(self, image_path):
        result = self.reader.readtext(str(image_path))
        return " ".join([text for (_, text, _) in result])

def main():
    queries = load_queries(categories=["ocr"])
    total_eval = min(10, len(queries))
    print(f"Comparing PaddleOCR vs EasyOCR on {total_eval} queries...")

    paddle_eval = PaddleOCREvaluator()
    easy_eval = EasyOCREvaluator()

    paddle_hits = 0
    easy_hits = 0
    total = 0

    for q in tqdm(queries[:total_eval], desc="Comparing OCR"):
        query_text = q["query_text"]
        entities = q.get("metadata", {}).get("entities", [query_text])
        
        paddle_found = False
        easy_found = False
        
        for interval in q["ground_truth"]["acceptable_intervals"]:
            frames = extract_ground_truth_frames(interval["video_id"], interval["start_ms"], interval["end_ms"])
            for frame_path in frames:
                pad_text = paddle_eval.evaluate(frame_path)
                eas_text = easy_eval.evaluate(frame_path)
                
                if any(keyword_match(e, pad_text) for e in entities): paddle_found = True
                if any(keyword_match(e, eas_text) for e in entities): easy_found = True
                
        if paddle_found: paddle_hits += 1
        if easy_found: easy_hits += 1
        total += 1

    print("\n" + "="*50)
    print("OCR MODEL COMPARISON RESULTS (Recall @ GT)")
    print("="*50)
    print(f"PaddleOCR : {paddle_hits}/{total} ({(paddle_hits/total)*100:.2f}%)")
    print(f"EasyOCR   : {easy_hits}/{total} ({(easy_hits/total)*100:.2f}%)")
    print("="*50)

if __name__ == "__main__":
    main()
