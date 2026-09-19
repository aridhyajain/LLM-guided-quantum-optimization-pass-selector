def score_explanation(results):
    total = len(results)
    correct = sum(results.values())
    return correct / total if total > 0 else 0