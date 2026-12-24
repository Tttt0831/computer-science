class Store:
    def __init__(self):
        self.data = {}
    def put(self, key, value, now, ttl):
        if ttl <= 0:
            raise ValueError('positive ttl required')
        self.data[key] = (value, now + ttl)
    def get(self, key, now):
        value, expires = self.data[key]
        if now >= expires:
            del self.data[key]
            raise KeyError(key)
        return value
store = Store()
store.put('session', 'active', now=0, ttl=10)
assert store.get('session', 9) == 'active'
try:
    store.get('session', 10)
except KeyError:
    print('expired')
else:
    raise AssertionError('expired value returned')
