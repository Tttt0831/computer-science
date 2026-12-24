from collections import OrderedDict
class LRU:
    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError('positive capacity required')
        self.capacity = capacity
        self.data = OrderedDict()
    def get(self, key):
        if key not in self.data:
            raise KeyError(key)
        self.data.move_to_end(key)
        return self.data[key]
    def put(self, key, value):
        self.data[key] = value
        self.data.move_to_end(key)
        if len(self.data) > self.capacity:
            self.data.popitem(last=False)

cache = LRU(2)
cache.put('A', 1); cache.put('B', 2)
assert cache.get('A') == 1
cache.put('C', 3)
assert list(cache.data) == ['A', 'C']
cache.put('A', 9)
assert cache.get('A') == 9
print(list(cache.data.items()))
