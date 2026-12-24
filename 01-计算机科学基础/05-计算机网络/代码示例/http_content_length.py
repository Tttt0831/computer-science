text = '你好'
body = text.encode('utf-8')
assert len(text) == 2 and len(body) == 6
print('characters:', len(text), 'bytes:', len(body))
