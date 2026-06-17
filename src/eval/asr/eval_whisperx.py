import sys
from pathlib import Path
import argparse
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent.parent))
from eval.dataset import load_queries, get_video_path
from eval.metrics import keyword_match

class WhisperXEvaluator:
    def __init__(self, device="cuda"):
        self.device = device
        print("Loading WhisperX model (large-v3, vi)...")
        try:
            import whisperx
            self.model = whisperx.load_model("large-v3", self.device, compute_type="float16")
            self.is_loaded = True
        except ImportError:
            print("whisperx not installed. Please wait for pip install.")
            self.is_loaded = False
        except Exception as e:
            print(f"Error loading WhisperX: {e}")
            self.is_loaded = False
            
    def evaluate(self, audio_path, start_ms, end_ms):
        if not self.is_loaded:
            return ""
            
        # TODO: Cắt file mp4/wav tương ứng với start_ms và end_ms
        # Ở đây chạy tạm toàn bộ file để kiểm tra
        import whisperx
        audio = whisperx.load_audio(str(audio_path))
        
        # Slice audio (sample rate is usually 16000)
        start_idx = int((start_ms / 1000.0) * 16000)
        end_idx = int((end_ms / 1000.0) * 16000)
        audio_segment = audio[start_idx:end_idx] if end_idx > start_idx else audio
        
        if len(audio_segment) == 0:
            return ""
            
        result = self.model.transcribe(audio_segment, language="vi")
        
        full_text = " ".join([seg["text"] for seg in result["segments"]])
        return full_text

def main():
    parser = argparse.ArgumentParser(description="Evaluate WhisperX Model")
    args = parser.parse_args()

    categories_to_eval = ["audio_speech"]
    queries = load_queries(categories=categories_to_eval)
    print(f"Found {len(queries)} queries for {categories_to_eval}")

    evaluator = WhisperXEvaluator()

    total_eval = min(20, len(queries))
    hits = 0
    total = 0

    for q in tqdm(queries[:total_eval], desc="Evaluating WhisperX"):
        query_text = q["query_text"]
        gt_intervals = q["ground_truth"]["acceptable_intervals"]
        
        found_in_query = False
        
        for interval in gt_intervals:
            video_path = get_video_path(interval['video_id'])
            if video_path and video_path.exists():
                transcription = evaluator.evaluate(
                    video_path, 
                    interval["start_ms"], 
                    interval["end_ms"]
                )
                
                # Compare transcription with query_text using Keyword Matching
                if keyword_match(query_text, transcription):
                    found_in_query = True
                    break
        
        if found_in_query:
            hits += 1
        total += 1

    if total > 0:
        print(f"WhisperX Recall@GT: {hits}/{total} ({hits/total*100:.2f}%)")

if __name__ == "__main__":
    main()
