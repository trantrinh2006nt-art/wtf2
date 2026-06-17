import os
import json
import numpy as np
import argparse
from collections import defaultdict

def compute_tiou(pred_start, pred_end, gt_start, gt_end):
    intersection_start = max(pred_start, gt_start)
    intersection_end = min(pred_end, gt_end)
    intersection = max(0, intersection_end - intersection_start)
    union = (pred_end - pred_start) + (gt_end - gt_start) - intersection
    if union <= 0:
        return 0.0
    return intersection / union

def evaluate(gt_file, pred_file, iou_threshold=0.5):
    # Load GT
    gt_data = {}
    with open(gt_file, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            obj = json.loads(line)
            gt_data[obj["query_id"]] = obj
            
    # Load Pred
    pred_data = {}
    if os.path.exists(pred_file):
        with open(pred_file, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                obj = json.loads(line)
                pred_data[obj["query_id"]] = obj
                
    if not pred_data:
        print(f"Prediction file {pred_file} not found or empty.")
        return
        
    print(f"Loaded {len(gt_data)} GT queries, {len(pred_data)} Predictions.")
    
    # Initialize metric accumulators
    metrics = {
        "R@1": [], "R@5": [], "R@10": [],
        "MRR": [], "tIoU_top1": [], "AxIoU": []
    }
    aspect_recall = defaultdict(lambda: {"total": 0, "R@1": 0, "R@5": 0, "R@10": 0})
    latencies = []
    
    stage_survivals_acc = defaultdict(list)
    hard_negatives = []
    modality_rescues = defaultdict(int)
    
    for qid, gt_item in gt_data.items():
        if qid not in pred_data:
            continue
            
        pred_item = pred_data[qid]
        category = gt_item.get("query_category", "unknown")
        
        gt_intervals = gt_item["ground_truth"]["acceptable_intervals"]
        predicted_intervals = pred_item.get("predicted_intervals", [])
        
        # Sort predictions by confidence descending just in case
        predicted_intervals.sort(key=lambda x: x.get("confidence", 0), reverse=True)
        
        # Determine matches
        matches = [] # list of True/False for each predicted interval
        tiou_scores = []
        for pred in predicted_intervals:
            max_iou = 0
            for gt in gt_intervals:
                if pred["video_id"] != gt["video_id"]:
                    continue
                iou = compute_tiou(pred["start_ms"], pred["end_ms"], gt["start_ms"], gt["end_ms"])
                max_iou = max(max_iou, iou)
            matches.append(max_iou >= iou_threshold)
            tiou_scores.append(max_iou)
            
        # Hard Negatives collection
        for idx, (match, pred) in enumerate(zip(matches, predicted_intervals)):
            if not match and pred.get("confidence", 0) > 0.8: # high confidence wrong prediction
                hard_negatives.append({
                    "query_id": qid,
                    "video_id": pred["video_id"],
                    "start_ms": pred["start_ms"],
                    "end_ms": pred["end_ms"],
                    "confidence": pred["confidence"],
                    "category": category
                })
        
        # Calculate Metrics for this query
        r1 = 1 if len(matches) > 0 and any(matches[:1]) else 0
        r5 = 1 if len(matches) > 0 and any(matches[:5]) else 0
        r10 = 1 if len(matches) > 0 and any(matches[:10]) else 0
        
        metrics["R@1"].append(r1)
        metrics["R@5"].append(r5)
        metrics["R@10"].append(r10)
        
        # MRR
        mrr = 0
        for rank, match in enumerate(matches):
            if match:
                mrr = 1.0 / (rank + 1)
                break
        metrics["MRR"].append(mrr)
        
        # Top 1 tIoU
        t1_iou = tiou_scores[0] if len(tiou_scores) > 0 else 0
        metrics["tIoU_top1"].append(t1_iou)
        
        # AxIoU (Simplified: average of R@1 * tIoU)
        metrics["AxIoU"].append(r1 * t1_iou)
        
        # Aspect Recall
        aspect_recall[category]["total"] += 1
        aspect_recall[category]["R@1"] += r1
        aspect_recall[category]["R@5"] += r5
        aspect_recall[category]["R@10"] += r10
        
        # System & Stage metrics
        meta = pred_item.get("metadata", {})
        if "latency_ms" in meta:
            latencies.append(meta["latency_ms"])
            
        if "stage_survivals" in meta:
            for k, v in meta["stage_survivals"].items():
                stage_survivals_acc[k].append(v)
                
        # Unique Rescue Rate (if top1 is match, which modality provided it?)
        if r1 and len(predicted_intervals) > 0:
            mod_source = predicted_intervals[0].get("modality_source", "unknown")
            modality_rescues[mod_source] += 1
            
    # Aggregation & Printing
    print("\n" + "="*60)
    print(f"BENCHMARK EVALUATION RESULTS (IoU Threshold: {iou_threshold})")
    print("="*60)
    
    print("\n[1] STANDARD METRICS")
    print(f"Recall@1  : {np.mean(metrics['R@1'])*100:6.2f}%")
    print(f"Recall@5  : {np.mean(metrics['R@5'])*100:6.2f}%")
    print(f"Recall@10 : {np.mean(metrics['R@10'])*100:6.2f}%")
    print(f"MRR       : {np.mean(metrics['MRR']):6.4f}")
    print(f"Top-1 tIoU: {np.mean(metrics['tIoU_top1']):6.4f}")
    print(f"AxIoU     : {np.mean(metrics['AxIoU']):6.4f}")
    
    print("\n[2] ASPECT RECALL (By Category)")
    print(f"{'Category':<25} | {'Total':<6} | {'R@1':<6} | {'R@5':<6} | {'R@10':<6}")
    print("-" * 65)
    for cat, counts in sorted(aspect_recall.items()):
        tot = counts["total"]
        if tot == 0: continue
        print(f"{cat:<25} | {tot:<6} | {counts['R@1']/tot*100:>5.1f}% | {counts['R@5']/tot*100:>5.1f}% | {counts['R@10']/tot*100:>5.1f}%")
        
    print("\n[3] SYSTEM METRICS")
    if latencies:
        print(f"Latency p50: {np.percentile(latencies, 50):.2f} ms")
        print(f"Latency p95: {np.percentile(latencies, 95):.2f} ms")
    else:
        print("No latency data provided.")
        
    print("\n[4] DIAGNOSTIC METRICS")
    if stage_survivals_acc:
        print("Average Stage Survivals:")
        for k, v in stage_survivals_acc.items():
            print(f"  - {k}: {np.mean(v):.1f} candidates")
            
    print("\nUnique Rescue Rate (Modality of Correct Top-1):")
    total_rescues = sum(modality_rescues.values())
    if total_rescues > 0:
        for mod, count in modality_rescues.items():
            print(f"  - {mod}: {count} ({count/total_rescues*100:.1f}%)")
            
    print(f"\nHard-negative Confusion Profile:")
    print(f"  Found {len(hard_negatives)} high-confidence (>0.8) FALSE POSITIVES.")
    # Show top 5 worst hard negatives
    hard_negatives.sort(key=lambda x: x["confidence"], reverse=True)
    for i, hn in enumerate(hard_negatives[:5]):
        print(f"  {i+1}. Query: {hn['query_id']} | Category: {hn['category']} | Predicted: {hn['video_id']} [{hn['start_ms']}-{hn['end_ms']}] | Confidence: {hn['confidence']:.4f}")
        
    print("\n" + "="*60 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate VER predictions against Ground Truth.")
    parser.add_argument("--gt", default="dataset/queries/synthetic_queries.jsonl", help="Path to ground truth JSONL")
    parser.add_argument("--pred", default="dataset/queries/predictions_dummy.jsonl", help="Path to predictions JSONL")
    parser.add_argument("--iou", type=float, default=0.5, help="Temporal IoU threshold for matching")
    args = parser.parse_args()
    
    evaluate(args.gt, args.pred, args.iou)
