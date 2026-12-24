#include <iostream>
#include <vector>
void increment_copy(int value) { ++value; }
void increment_original(int& value) { ++value; }
int sum(const std::vector<int>& values) {
    int total = 0;
    for (int value : values) { total += value; }
    return total;
}
int main() {
    int value = 3;
    increment_copy(value);
    increment_original(value);
    int& alias = value;
    int* pointer = &value;
    *pointer = 8;
    std::cout << value << ' ' << alias << '\n';
    std::vector<int> a = {1, 2};
    auto b = a;
    b[0] = 9;
    std::cout << a[0] << ' ' << b[0] << ' ' << sum(a) << '\n';
    pointer = nullptr;
    if (pointer == nullptr) { std::cout << "empty pointer\n"; }
}
