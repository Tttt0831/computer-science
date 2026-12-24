def shape(matrix):
    if not matrix or not matrix[0]:
        raise ValueError("matrix must be non-empty")
    columns = len(matrix[0])
    if any(len(row) != columns for row in matrix):
        raise ValueError("ragged matrix")
    return len(matrix), columns

def matmul(left, right):
    rows, inner = shape(left)
    right_rows, columns = shape(right)
    if inner != right_rows:
        raise ValueError("incompatible shapes")
    output = [[0] * columns for _ in range(rows)]
    for i in range(rows):
        for j in range(columns):
            for k in range(inner):
                output[i][j] += left[i][k] * right[k][j]
    return output

result = matmul([[1, 2, 3], [4, 5, 6]], [[7, 8], [9, 10], [11, 12]])
assert result == [[58, 64], [139, 154]]
print(result)
for left, right in [([], [[1]]), ([[1], [2, 3]], [[1]]), ([[1, 2]], [[1]])]:
    try:
        matmul(left, right)
    except ValueError:
        continue
    raise AssertionError("invalid shape accepted")
