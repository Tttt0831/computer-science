#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <vector>
long long sum_squares(int limit) {
    long long total = 0;
    for (int value = 0; value < limit; ++value) {
        total += 1LL * value * value;
    }
    return total;
}
int main() {
    int limit = 0;
    if (!(std::cin >> limit) || limit != 10000) {
        std::cout << "enter 10000 for this comparison\n";
        return 0;
    }
    using Clock = std::chrono::steady_clock;
    std::vector<double> durations;
    long long result = 0;
    for (int repeat = 0; repeat < 9; ++repeat) {
        auto start = Clock::now();
        result = sum_squares(limit);
        auto finish = Clock::now();
        if (result != 333283335000LL) { throw std::runtime_error("wrong result"); }
        durations.push_back(std::chrono::duration<double>(finish - start).count());
    }
    std::sort(durations.begin(), durations.end());
    std::cout << "result: " << result << '\n';
    std::cout << "median_seconds: " << durations[durations.size() / 2] << '\n';
}
