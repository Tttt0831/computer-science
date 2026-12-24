counts = {}
for word in ['cat', 'dog', 'cat', 'bird']:
    counts[word] = counts.get(word, 0) + 1
assert counts == {'cat': 2, 'dog': 1, 'bird': 1}
print(sorted(counts.items()))
