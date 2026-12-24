def validate(client_tag, current_tag, body):
    if client_tag == current_tag:
        return 304, b''
    return 200, body
assert validate('v1', 'v1', b'new') == (304, b'')
assert validate('v0', 'v1', b'new') == (200, b'new')
print(validate('v1', 'v1', b'new')[0], validate('v0', 'v1', b'new')[0])
