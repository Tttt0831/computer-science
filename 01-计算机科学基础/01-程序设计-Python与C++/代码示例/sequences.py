scores = [80, 90, 100]
print(scores[0], scores[-1], scores[1:3])
scores.append(60)
scores[0] = 85
last = scores.pop()
print(scores, last, len(scores))
name = "Python"
print(name[:2], name[::2])
point = (3, 4)
x, y = point
print(x, y)
