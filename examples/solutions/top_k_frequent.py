from collections import Counter


def top_k_frequent(words, k):
    if k <= 0 or not words:
        return []
    counts = Counter(words)
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [w for w, c in ordered[:k]]
