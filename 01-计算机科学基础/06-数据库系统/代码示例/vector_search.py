import math
def cosine(left, right):
    if len(left) != len(right) or not left:
        raise ValueError('incompatible dimensions')
    a = math.sqrt(sum(x*x for x in left))
    b = math.sqrt(sum(x*x for x in right))
    if a == 0 or b == 0:
        raise ValueError('zero vector')
    return sum(x*y for x,y in zip(left,right)) / (a*b)
query = [1.0, 0.0]
documents = {'A': [1.0,0.0], 'B': [0.0,1.0], 'C': [1.0,1.0]}
ranked = sorted(documents, key=lambda key: (-cosine(query, documents[key]), key))
assert ranked == ['A','C','B']
print(ranked)
