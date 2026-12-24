log = [('begin', 1), ('set', 1, 'count', 3), ('commit', 1),
       ('begin', 2), ('set', 2, 'count', 9)]
pending = {}
state = {}
for entry in log:
    kind, transaction = entry[:2]
    if kind == 'begin':
        pending[transaction] = []
    elif kind == 'set':
        pending[transaction].append((entry[2], entry[3]))
    elif kind == 'commit':
        for key, value in pending.pop(transaction):
            state[key] = value
assert state == {'count': 3}
print(state)
