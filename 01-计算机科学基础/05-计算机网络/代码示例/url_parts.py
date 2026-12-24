from urllib.parse import urlsplit, parse_qs
url = urlsplit('https://example.test:8443/notes?page=2&tag=cpu#part1')
query = parse_qs(url.query)
assert url.port == 8443 and query['page'] == ['2']
print(url.scheme, url.hostname, url.port, url.path)
print(query['tag'][0], url.fragment)
