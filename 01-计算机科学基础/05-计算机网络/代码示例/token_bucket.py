class Bucket:
    def __init__(self, capacity, rate):
        if capacity <= 0 or rate <= 0:
            raise ValueError('positive capacity and rate required')
        self.capacity = capacity
        self.rate = rate
        self.tokens = float(capacity)
        self.updated = 0.0
    def allow(self, now):
        if now < self.updated:
            raise ValueError('time moved backwards')
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
        self.updated = now
        if self.tokens < 1:
            return False
        self.tokens -= 1
        return True
bucket = Bucket(2, 1)
result = [bucket.allow(t) for t in [0, 0, 0, 0.5, 1.0]]
assert result == [True, True, False, False, True]
print(result)
