import struct
value = 0x12345678
little = struct.pack('<I', value)
big = struct.pack('>I', value)
assert struct.unpack('>I', big)[0] == value
print(little.hex(), big.hex())
print('A'.encode('utf-8').hex())
