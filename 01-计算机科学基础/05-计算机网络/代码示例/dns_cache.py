cache = {}
authority = {'service.test': '192.0.2.10'}
def resolve(name, now):
    if name in cache:
        value, expires = cache[name]
        if now < expires:
            return value, 'cache'
    value = authority[name]
    cache[name] = (value, now + 30)
    return value, 'authority'
assert resolve('service.test', 0) == ('192.0.2.10', 'authority')
authority['service.test'] = '192.0.2.20'
print(resolve('service.test', 10))
print(resolve('service.test', 30))
