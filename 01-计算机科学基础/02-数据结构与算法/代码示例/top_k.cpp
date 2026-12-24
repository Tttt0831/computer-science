#include <cassert>
#include <functional>
#include <iostream>
#include <queue>
#include <vector>
int main() {
    const std::size_t k = 3;
    std::priority_queue<int, std::vector<int>, std::greater<int>> heap;
    for (int value : {3, 9, 1, 9, 5}) {
        if (heap.size() < k) { heap.push(value); }
        else if (value > heap.top()) { heap.pop(); heap.push(value); }
    }
    std::vector<int> result;
    while (!heap.empty()) { result.push_back(heap.top()); heap.pop(); }
    assert((result == std::vector<int>{5, 9, 9}));
    for (int value : result) { std::cout << value << ' '; }
    std::cout << '\n';
}
