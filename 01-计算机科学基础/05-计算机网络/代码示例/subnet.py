import ipaddress
network = ipaddress.ip_network('192.168.10.0/26')
assert network.num_addresses == 64
assert ipaddress.ip_address('192.168.10.62') in network
assert ipaddress.ip_address('192.168.10.64') not in network
hosts = list(network.hosts())
print(network.network_address, network.broadcast_address, len(hosts))
print(hosts[0], hosts[-1])
