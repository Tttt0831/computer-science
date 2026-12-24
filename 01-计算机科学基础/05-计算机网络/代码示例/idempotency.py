class Payments:
    def __init__(self):
        self.balance = 100
        self.results = {}
    def charge(self, key, amount):
        if key in self.results:
            previous, result = self.results[key]
            if previous != amount:
                raise ValueError('key reused with different input')
            return result.copy()
        if amount <= 0 or amount > self.balance:
            raise ValueError('invalid amount')
        self.balance -= amount
        result = {'balance': self.balance}
        self.results[key] = (amount, result)
        return result.copy()
payments = Payments()
assert payments.charge('order-1', 30) == {'balance': 70}
assert payments.charge('order-1', 30) == {'balance': 70}
assert payments.balance == 70
try:
    payments.charge('order-1', 40)
except ValueError:
    print('mismatched retry rejected')
else:
    raise AssertionError('key conflict accepted')
print(payments.balance)
