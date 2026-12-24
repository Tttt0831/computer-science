left = [(1, 'Lin'), (2, 'Mei'), (3, 'Bo')]
right = [(1, 80), (1, 90), (2, 95)]
buckets = {}
for student_id, score in right:
    buckets.setdefault(student_id, []).append(score)
result = [(name, score) for student_id, name in left
          for score in buckets.get(student_id, [])]
reference = [(name, score) for student_id, name in left
             for other_id, score in right if student_id == other_id]
assert result == reference
print(result)
