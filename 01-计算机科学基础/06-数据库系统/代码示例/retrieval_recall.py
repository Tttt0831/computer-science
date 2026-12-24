exact_top3 = ['A', 'B', 'C']
approximate_top3 = ['A', 'D', 'C']
recall = len(set(exact_top3) & set(approximate_top3)) / 3
assert abs(recall - 2/3) < 1e-12
print('recall@3:', round(recall, 3))
