def flatten_nested(nested):
    result = []
    extend = result.extend
    for sub in nested:
        extend(sub)
    return result
