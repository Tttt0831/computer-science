import ipaddress
routes = [('0.0.0.0/0', 'default'), ('10.0.0.0/8', 'internal'),
          ('10.1.2.0/24', 'local-gateway')]
target = ipaddress.ip_address('10.1.2.9')
matches = [(ipaddress.ip_network(prefix), hop) for prefix, hop in routes
           if target in ipaddress.ip_network(prefix)]
network, hop = max(matches, key=lambda item: item[0].prefixlen)
assert hop == 'local-gateway'
print(network, hop)
