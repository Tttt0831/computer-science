import ipaddress
first = ipaddress.ip_address('192.168.10.7')
loopback = ipaddress.ip_address('::1')
assert first.version == 4
assert loopback.version == 6 and loopback.is_loopback
print(first.version, loopback.version, loopback.is_loopback)
