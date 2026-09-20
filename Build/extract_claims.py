def extract_claims(text):
    claims = []
    if "reduce depth" in text:
        claims.append("depth")
    if "reduce cx" in text:
        claims.append("cx")
    return claims