#include <algorithm>
#include <cassert>
#include <iostream>
#include <vector>
int main() {
    std::vector<int> values = {4, 2, 1, 2};
    std::sort(values.begin(), values.end());
    auto position = std::lower_bound(values.begin(), values.end(), 2);
    assert(position != values.end() && *position == 2);
    std::cout << (position - values.begin()) << '\n';
    auto missing = std::lower_bound(values.begin(), values.end(), 5);
    std::cout << (missing == values.end()) << '\n';
}
