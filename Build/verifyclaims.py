def verify_claims(original, optimized, claims):
    results = {}

    if "depth" in claims:
        results["depth"] = optimized.depth() < original.depth()

    if "cx" in claims:
        results["cx"] = optimized.count_ops().get("cx",0) < original.count_ops().get("cx",0)

    return results