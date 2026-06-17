import sys
from pathlib import Path
import argparse
from tqdm import tqdm
import torch

sys.path.append(str(Path(__file__).parent.parent.parent))
from eval.dataset import load_queries, get_video_path
from eval.metrics import keyword_match, calculate_wer

class WhisperXEvaluator:
    def __init__(self, device="cuda"):
        print("Loading WhisperX model (large-v3, vi)...")
        import whisperx
        self.model = whisperx.load_model("large-v3", device, compute_type="float16")
            
    def evaluate(self, audio_path, start_ms, end_ms):
        import whisperx
        audio = whisperx.load_audio(str(audio_path))
        start_idx = int((start_ms / 1000.0) * 16000)
        end_idx = int((end_ms / 1000.0) * 16000)
        audio_segment = audio[start_idx:end_idx] if end_idx > start_idx else audio
        if len(audio_segment) == 0: return ""
        result = self.model.transcribe(audio_segment, language="vi")
        return " ".join([seg["text"] for seg in result["segments"]])

class PhoWhisperEvaluator:
    def __init__(self, device="cuda"):
        print("Loading PhoWhisper model (vinai/PhoWhisper-base)...")
        from transformers import WhisperProcessor, WhisperForConditionalGeneration
        self.device = device
        self.processor = WhisperProcessor.from_pretrained("vinai/PhoWhisper-base")
        self.model = WhisperForConditionalGeneration.from_pretrained("vinai/PhoWhisper-base").to(device)

    def evaluate(self, audio_path, start_ms, end_ms):
        import librosa
        audio, sr = librosa.load(str(audio_path), sr=16000)
        start_idx = int((start_ms / 1000.0) * 16000)
        end_idx = int((end_ms / 1000.0) * 16000)
        audio_segment = audio[start_idx:end_idx] if end_idx > start_idx else audio
        if len(audio_segment) == 0: return ""
        
        inputs = self.processor(audio_segment, sampling_rate=16000, return_tensors="pt").to(self.device)
        predicted_ids = self.model.generate(**inputs, language="vi")
        transcription = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        return transcription

def main():
    queries = load_queries(categories=["audio_speech"])
    total_eval = min(10, len(queries))
    print(f"Comparing WhisperX vs PhoWhisper on {total_eval} queries...")

    whisperx_eval = WhisperXEvaluator()
    phowhisper_eval = PhoWhisperEvaluator()

    whisperx_hits = 0
    phowhisper_hits = 0
    total = 0

    for q in tqdm(queries[:total_eval], desc="Comparing ASR"):
        query_text = q["query_text"]
        gt_intervals = q["ground_truth"]["acceptable_intervals"]
        
        wx_found = False
        pw_found = False
        
        for interval in gt_intervals:
            video_path = get_video_path(interval['video_id'])
            if video_path and video_path.exists():
                wx_text = whisperx_eval.evaluate(video_path, interval["start_ms"], interval["end_ms"])
                pw_text = phowhisper_eval.evaluate(video_path, interval["start_ms"], interval["end_ms"])
                
                if keyword_match(query_text, wx_text): wx_found = True
                if keyword_match(query_text, pw_text): pw_found = True
                
        if wx_found: whisperx_hits += 1
        if pw_found: phowhisper_hits += 1
        total += 1

    print("\n" + "="*50)
    print("ASR MODEL COMPARISON RESULTS (Recall @ GT)")
    print("="*50)
    print(f"WhisperX (large-v3) : {whisperx_hits}/{total} ({(whisperx_hits/total)*100:.2f}%)")
    print(f"PhoWhisper (base)   : {phowhisper_hits}/{total} ({(phowhisper_hits/total)*100:.2f}%)")
    print("="*50)

if __name__ == "__main__":
    main()
