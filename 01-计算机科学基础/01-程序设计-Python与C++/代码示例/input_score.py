try:
    text = input()
    score = int(text)
    if not 0 <= score <= 100:
        raise ValueError("score must be between 0 and 100")
except ValueError as error:
    print("invalid:", error)
else:
    print("next score:", min(score + 5, 100))
