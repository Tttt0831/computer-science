page_size = 4096
page_table = {2: 7}
virtual_address = 8197
page, offset = divmod(virtual_address, page_size)
physical_address = page_table[page] * page_size + offset
assert (page, offset, physical_address) == (2, 5, 28677)
print(page, offset, physical_address)
