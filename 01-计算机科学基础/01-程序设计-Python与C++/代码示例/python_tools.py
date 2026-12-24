scores = [80, -1, 100]
valid = []
for score in scores:
    if score >= 0:
        valid.append(score)
same = [score for score in scores if score >= 0]
print(valid == same)
labels = [f"#{index}: {score}" for index, score in enumerate(valid, start=1)]
print(labels)
for name, score in zip(["Lin", "Mei"], valid):
    print(f"{name}: {score:.1f}")
records = [("Lin", 80), ("Mei", 100), ("Bo", 90)]
print(sorted(records, key=lambda item: item[1], reverse=True))
first, *rest = valid
print(first, rest)
