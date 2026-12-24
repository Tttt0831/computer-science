page_size = 4096
spaces = {'A': {1: 3}, 'B': {1: 8}}
def translate(process, address):
    page, offset = divmod(address, page_size)
    frame = spaces[process][page]
    return frame * page_size + offset
address = 4101
assert translate('A', address) == 12293
assert translate('B', address) == 32773
print(translate('A', address), translate('B', address))
