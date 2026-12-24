import hashlib
import json
def manifest_digest(records):
    normalized = sorted(records, key=lambda item: item['id'])
    payload = json.dumps(normalized, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()
records = [{'id':'B','sha256':'bb'}, {'id':'A','sha256':'aa'}]
first = manifest_digest(records)
second = manifest_digest(list(reversed(records)))
assert first == second and len(first) == 64
assert first != manifest_digest([{'id':'A','sha256':'changed'}])
print('order independent:', first == second, 'hex length:', len(first))
