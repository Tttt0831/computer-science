total_budget_ms = 1000
elapsed_ms = 180
reserve_ms = 120
remaining_ms = max(0, total_budget_ms - elapsed_ms - reserve_ms)
attempt_ms = 250
assert remaining_ms == 700 and remaining_ms // attempt_ms == 2
print('remaining_ms:', remaining_ms, 'full_attempts:', remaining_ms // attempt_ms)
