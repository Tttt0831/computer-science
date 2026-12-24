rows = [(1, 'Lin', 80), (2, 'Mei', 95), (3, 'Bo', 75)]
columns = {'id': [row[0] for row in rows],
           'name': [row[1] for row in rows],
           'score': [row[2] for row in rows]}
row_sum = sum(row[2] for row in rows)
column_sum = sum(columns['score'])
assert row_sum == column_sum == 250
print(row_sum, column_sum)
