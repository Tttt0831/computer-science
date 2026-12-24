def summarize(scores):
    total = 0
    count = 0
    for score in scores:
        if 0 <= score <= 100:
            total += score
            count += 1
    if count == 0:
        return None
    return count, total, total / count

result = summarize([80, -1, 100, 120])
if result is None:
    print("no valid scores")
else:
    count, total, average = result
    print(count, total, average)
print(summarize([-1, 120]))
