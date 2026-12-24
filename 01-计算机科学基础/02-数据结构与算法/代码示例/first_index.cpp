#include <cassert>
#include <iostream>
#include <vector>
int first_index(const std::vector<int>& values, int target) {
    // Teaching contract: values.size() fits in int.
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (values[i] == target) { return static_cast<int>(i); }
    }
    return -1;
}
int main() {
    assert(first_index({}, 4) == -1);
    assert(first_index({4, 2, 4}, 4) == 0);
    assert(first_index({4, 2, 4}, 9) == -1);
    std::cout << first_index({7, 3, 8}, 3) << '\n';
}
