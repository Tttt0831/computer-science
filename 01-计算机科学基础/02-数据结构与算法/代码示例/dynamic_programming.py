def minimum_coins(coins, amount):
    if amount < 0 or any(coin <= 0 for coin in coins):
        raise ValueError('positive coins, non-negative amount required')
    unreachable = amount + 1
    dp = [unreachable] * (amount + 1)
    dp[0] = 0
    for value in range(1, amount + 1):
        for coin in coins:
            if coin <= value:
                dp[value] = min(dp[value], dp[value - coin] + 1)
    return None if dp[amount] == unreachable else dp[amount]

assert minimum_coins([1, 3, 4], 6) == 2
assert minimum_coins([2], 3) is None
assert minimum_coins([], 0) == 0
print(minimum_coins([1, 3, 4], 6))
