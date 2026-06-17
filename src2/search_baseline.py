import json
import math
import re
from collections import Counter
from pathlib import Path

import faiss
import numpy as np


# --- 1. BM25 IMPLEMENTATION ---
class SimpleBM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.avgdl = 0
        self.doc_freqs = []
        self.idf = {}
        self.doc_len = []
        self._initialize(corpus)

    def _initialize(self, corpus):
        df = {}
        num_wd = 0
        for document in corpus:
            self.doc_len.append(len(document))
            num_wd += len(document)
            frequencies = Counter(document)
            self.doc_freqs.append(frequencies)
            for word in frequencies:
                if word not in df:
                    df[word] = 0
                df[word] += 1
        
        self.avgdl = num_wd / self.corpus_size if self.corpus_size > 0 else 0
        
        for word, freq in df.items():
            idf = math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
            self.idf[word] = idf

    def get_scores(self, query):
        scores = [0.0] * self.corpus_size
        for q in query:
            if q not in self.idf:
                continue
            idf = self.idf[q]
            for i, doc in enumerate(self.doc_freqs):
                freq = doc.get(q, 0)
                if freq == 0:
                    continue
                dl = self.doc_len[i]
                norm = 1 - self.b + self.b * (dl / self.avgdl)
                score = idf * (freq * (self.k1 + 1)) / (freq + self.k1 * norm)
                scores[i] += score
        return scores

# --- 2. UTILS ---
def tokenize(text):
    if not text:
        return []
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    return text.split()

def compute_iou(pred_start, pred_end, gt_intervals):
    max_iou = 0.0
    for interval in gt_intervals:
        gt_start = interval['start_ms'] / 1000.0
        gt_end = interval['end_ms'] / 1000.0
        
        intersection = max(0, min(pred_end, gt_end) - max(pred_start, gt_start))
        union = (pred_end - pred_start) + (gt_end - gt_start) - intersection
        
        iou = intersection / union if union > 0 else 0
        if iou > max_iou:
            max_iou = iou
    return max_iou

def rrf(rankings: list, k=60):
    """
    Reciprocal Rank Fusion.
    rankings: danh sách các list, mỗi list chứa index của văn bản đã được sort theo điểm.
    """
    rrf_score = {}
    for ranking in rankings:
        for rank, doc_idx in enumerate(ranking):
            if doc_idx not in rrf_score:
                rrf_score[doc_idx] = 0.0
            rrf_score[doc_idx] += 1.0 / (k + rank + 1)
    
    # Sắp xếp lại theo điểm RRF giảm dần
    sorted_indices = sorted(rrf_score.keys(), key=lambda x: rrf_score[x], reverse=True)
    return sorted_indices

import torch
from transformers import AutoTokenizer, AutoModel

def get_query_embedding(query_text, model, tokenizer):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoded_input = tokenizer([query_text], padding=True, truncation=True, return_tensors='pt', max_length=512).to(device)
    with torch.no_grad():
        model_output = model(**encoded_input)
        sentence_embeddings = model_output[0][:, 0]
        sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
    return sentence_embeddings.cpu().numpy()

# --- 3. MAIN PIPELINE ---
def main():
    print("Khoi chay Baseline Text Retrieval (BM25 + BGE-M3 + RRF)")
    
    base_dir = Path(__file__).resolve().parent.parent
    segments_path = base_dir / "data" / "processed" / "unified_segments.json"
    queries_path = base_dir / "dataset" / "queries" / "test_queries.jsonl"
    faiss_path = base_dir / "data" / "index" / "bge_m3.index"
    
    print("1. Loading Data & Models...")
    with open(segments_path, "r", encoding="utf-8") as f:
        segments = json.load(f)
    print(f"   => Loaded {len(segments)} segments.")
    
    print("   => Building BM25 Index...")
    corpus = [tokenize(seg["text"]) for seg in segments]
    bm25 = SimpleBM25(corpus)
    
    print("   => Loading FAISS Index & BGE-M3 Model...")
    faiss_index = faiss.read_index(str(faiss_path))
    
    tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    model = AutoModel.from_pretrained("BAAI/bge-m3")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    queries = []
    with open(queries_path, "r", encoding="utf-8-sig") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if line:
                try:
                    q = json.loads(line)
                    # Chỉ lấy các truy vấn dành cho video K01_V001 để test
                    gt_intervals = q.get("ground_truth", {}).get("acceptable_intervals", [])
                    if gt_intervals and gt_intervals[0].get("video_id") == "K01_V001":
                        queries.append(q)
                except json.JSONDecodeError as e:
                    print(f"   => Bo qua JSON bi loi o dong {i+1}: {e}")
    print(f"   => Loaded {len(queries)} queries dành cho K01_V001.")
    
    print("\n2. Retrieval & Evaluation...")
    total_iou = 0.0
    total_recall_at_1 = 0
    total_recall_at_5 = 0
    valid_queries = 0
    
    metrics_by_category = {}
    
    for q in queries:
        query_text = q.get("query_text", "")
        gt_intervals = q.get("ground_truth", {}).get("acceptable_intervals", [])
        query_category = q.get("query_category", "unknown")
        
        if not gt_intervals:
            continue
            
        valid_queries += 1
        if query_category not in metrics_by_category:
            metrics_by_category[query_category] = {"iou": 0.0, "r1": 0, "r5": 0, "count": 0}
        
        # --- SPARSE (BM25) ---
        tokenized_q = tokenize(query_text)
        bm25_scores = bm25.get_scores(tokenized_q)
        bm25_ranking = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)
        
        # --- DENSE (BGE-M3 / FAISS) ---
        q_emb = get_query_embedding(query_text, model, tokenizer)
        distances, indices = faiss_index.search(q_emb, len(segments))
        dense_ranking = indices[0].tolist()
        
        # --- FUSION (RRF) ---
        final_ranking = rrf([bm25_ranking, dense_ranking])
        
        # Đánh giá trên final_ranking
        top1_idx = final_ranking[0]
        top1_seg = segments[top1_idx]
        iou_top1 = compute_iou(top1_seg["start_time"], top1_seg["end_time"], gt_intervals)
        
        total_iou += iou_top1
        metrics_by_category[query_category]["iou"] += iou_top1
        metrics_by_category[query_category]["count"] += 1
        
        if iou_top1 >= 0.3:
            total_recall_at_1 += 1
            metrics_by_category[query_category]["r1"] += 1
            
        hit_at_5 = False
        for idx in final_ranking[:5]:
            seg = segments[idx]
            if compute_iou(seg["start_time"], seg["end_time"], gt_intervals) >= 0.3:
                hit_at_5 = True
                break
        
        if hit_at_5:
            total_recall_at_5 += 1
            metrics_by_category[query_category]["r5"] += 1

    print("\n========================================")
    print(" KET QUA DANH GIA BASELINE (PHASE 1)")
    print("========================================")
    print(f" Total Evaluated Queries: {valid_queries}")
    print(f" Tong mIoU (Top 1)      : {total_iou / valid_queries:.4f}" if valid_queries else " Tong mIoU (Top 1)      : 0.0000")
    print(f" Tong Recall@1          : {total_recall_at_1 / valid_queries:.4f}" if valid_queries else " Tong Recall@1          : 0.0000")
    print(f" Tong Recall@5          : {total_recall_at_5 / valid_queries:.4f}" if valid_queries else " Tong Recall@5          : 0.0000")
    print("\n --- CHI TIET THEO CATEGORY ---")
    
    for cat, metrics in metrics_by_category.items():
        count = metrics["count"]
        if count == 0: continue
        cat_iou = metrics["iou"] / count
        cat_r1 = metrics["r1"] / count
        cat_r5 = metrics["r5"] / count
        print(f" + {cat.upper():<20} | Count: {count:<3} | mIoU: {cat_iou:.4f} | R@1: {cat_r1:.4f} | R@5: {cat_r5:.4f}")
    print("========================================")

if __name__ == "__main__":
    main()
