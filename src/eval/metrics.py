import re
import string

def normalize_text(text):
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def calculate_wer(reference, hypothesis):
    try:
        from jiwer import wer
        return wer(normalize_text(reference), normalize_text(hypothesis))
    except ImportError:
        # Fallback to basic word accuracy if jiwer is not available
        ref_words = normalize_text(reference).split()
        hyp_words = normalize_text(hypothesis).split()
        
        if not ref_words:
            return 0.0 if not hyp_words else 1.0
            
        # Very simple set-based overlap just as fallback (not real WER)
        ref_set = set(ref_words)
        hyp_set = set(hyp_words)
        intersection = ref_set.intersection(hyp_set)
        
        # Approximate WER
        return 1.0 - (len(intersection) / max(len(ref_set), 1))

def calculate_cer(reference, hypothesis):
    try:
        from jiwer import cer
        return cer(normalize_text(reference), normalize_text(hypothesis))
    except ImportError:
        # Basic character match fallback
        ref = normalize_text(reference)
        hyp = normalize_text(hypothesis)
        if not ref:
            return 0.0 if not hyp else 1.0
        # Edit distance approximation (placeholder)
        return 0.0 if ref == hyp else 1.0

def keyword_match(query, text):
    """Check if keywords in query appear in text."""
    q_norm = normalize_text(query)
    t_norm = normalize_text(text)
    
    # Check for exact substring
    if q_norm in t_norm:
        return True
        
    # Check for strong word overlap
    q_words = set(q_norm.split())
    t_words = set(t_norm.split())
    if not q_words:
        return False
        
    overlap = len(q_words.intersection(t_words)) / len(q_words)
    return overlap > 0.6  # If 60% of query words are in text, count as match
