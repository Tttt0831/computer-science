#include <algorithm>
#include <cassert>
#include <iostream>
#include <vector>
int main() {
    std::vector<int> coins = {1, 3, 4};
    const int amount = 6;
    std::vector<int> dp(amount + 1, amount + 1);
    dp[0] = 0;
    for (int value = 1; value <= amount; ++value) {
        for (int coin : coins) {
            if (coin <= value) {
                dp[value] = std::min(dp[value], dp[value - coin] + 1);
            }
        }
    }
    assert(dp[amount] == 2);
    std::cout << dp[amount] << '\n';
}
