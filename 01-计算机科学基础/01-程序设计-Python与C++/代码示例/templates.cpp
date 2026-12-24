#include <algorithm>
#include <iostream>
#include <vector>
template <typename T>
T larger(T left, T right) {
    return left < right ? right : left;
}
int main() {
    std::cout << larger(3, 7) << ' ' << larger(2.5, 1.5) << '\n';
    std::vector<int> values = {3, 1, 2};
    std::sort(values.begin(), values.end(), [](int a, int b) {
        return a > b;
    });
    for (int value : values) {
        std::cout << value << ' ';
    }
    std::cout << '\n';
}
