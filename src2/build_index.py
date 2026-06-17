import json
import math
from pathlib import Path
import numpy as np
import faiss


def build_temporal_segments(asr_data: list, segment_duration=5.0):
    """
    Nhóm các đoạn text từ ASR thành các chunk có độ dài cố định (vd: 5 giây).
    """
    if not asr_data:
        return []
        
    # Tính tổng thời gian video dựa trên end của đoạn cuối
    max_time = max([item["end"] for item in asr_data])
    num_chunks = int(max_time // segment_duration) + 1
    
    segments = []
    for i in range(num_chunks):
        start_time = round(i * segment_duration, 3)
        end_time = round((i + 1) * segment_duration, 3)
        
        # Lấy tất cả các đoạn ASR có overlap với khoảng này
        chunk_texts = []
        for asr in asr_data:
            # Điều kiện overlap
            if asr["start"] < end_time and asr["end"] > start_time:
                chunk_texts.append(asr["text"])
                
        # Gộp các text trùng lặp hoặc nối lại
        # Dùng dict.fromkeys để giữ nguyên thứ tự và xóa trùng lặp
        merged_text = " ".join(list(dict.fromkeys(chunk_texts))) if chunk_texts else ""
        
        segments.append({
            "segment_id": f"chunk_{i:05d}",
            "start_time": start_time,
            "end_time": end_time,
            "text": merged_text
        })
        
    return segments

import torch
from transformers import AutoTokenizer, AutoModel

def get_embeddings(texts, model, tokenizer, batch_size=16):
    model.eval()
    all_embeddings = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        encoded_input = tokenizer(batch_texts, padding=True, truncation=True, return_tensors='pt', max_length=512).to(device)
        with torch.no_grad():
            model_output = model(**encoded_input)
            sentence_embeddings = model_output[0][:, 0] # CLS pooling cho BGE-M3
            sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
            all_embeddings.append(sentence_embeddings.cpu().numpy())
            
    return np.vstack(all_embeddings)

def main():
    base_dir = Path(__file__).resolve().parent.parent
    asr_path = base_dir / "data" / "processed" / "asr_transcripts.json"
    segments_path = base_dir / "data" / "processed" / "unified_segments.json"
    index_dir = base_dir / "data" / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    faiss_path = index_dir / "bge_m3.index"
    
    print("1. Doc du lieu ASR...")
    with open(asr_path, "r", encoding="utf-8") as f:
        asr_data = json.load(f)
        
    print("2. Cat thanh cac chunk 5 giay (Temporal Alignment)...")
    segments = build_temporal_segments(asr_data, segment_duration=5.0)
    
    segments = [seg for seg in segments if seg["text"].strip()]
    
    print(f"   => Tao duoc {len(segments)} chunks co noi dung.")
    
    with open(segments_path, "w", encoding="utf-8") as f:
        json.dump(segments, f, ensure_ascii=False, indent=4)
        
    print("3. Tai model BGE-M3 de tao Dense Vector...")
    tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    model = AutoModel.from_pretrained("BAAI/bge-m3")
    
    texts = [seg["text"] for seg in segments]
    
    print("4. Bat dau embedding (chuyen van ban thanh vector)...")
    embeddings = get_embeddings(texts, model, tokenizer)
    
    dimension = embeddings.shape[1]
    
    print(f"5. Xay dung index FAISS (dimension={dimension})...")
    faiss_index = faiss.IndexFlatIP(dimension)
    faiss_index.add(embeddings)
    
    faiss.write_index(faiss_index, str(faiss_path))
    print(f"Hoan tat! Da luu FAISS index tai {faiss_path} va Segment metadata tai {segments_path}")

if __name__ == "__main__":
    main()
