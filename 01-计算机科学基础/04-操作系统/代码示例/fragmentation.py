free_blocks = [4, 3, 5]
request = 6
assert sum(free_blocks) >= request
assert not any(block >= request for block in free_blocks)
page_size = 4096
bytes_needed = 5000
pages = (bytes_needed + page_size - 1) // page_size
waste = pages * page_size - bytes_needed
print('total_free:', sum(free_blocks), 'fits_contiguously:', False)
print('pages:', pages, 'internal_waste:', waste)
