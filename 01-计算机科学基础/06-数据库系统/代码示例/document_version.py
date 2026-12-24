import json
def upgrade(document):
    if document.get('schema_version') != 1:
        raise ValueError('unsupported version')
    name = document.get('name')
    if not isinstance(name, str) or not name:
        raise ValueError('invalid name')
    return {'schema_version': 2, 'display_name': name, 'tags': []}
old = json.loads('{"schema_version":1,"name":"sample-A"}')
new = upgrade(old)
assert old == {'schema_version': 1, 'name': 'sample-A'}
assert new == {'schema_version': 2, 'display_name': 'sample-A', 'tags': []}
print(json.dumps(new, sort_keys=True))
