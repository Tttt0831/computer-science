def mean(values):
    if not values:
        raise ValueError("empty scores")
    return sum(values) / len(values)

if __name__ == "__main__":
    print(mean([80, 100]))
