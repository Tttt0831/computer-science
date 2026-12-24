#include <iostream>
#include <utility>
#include <vector>
std::vector<int> make_values() {
    std::vector<int> values = {1, 2, 3};
    return values;
}
int main() {
    auto original = make_values();
    auto copied = original;
    copied[0] = 9;
    auto moved = std::move(original);
    std::cout << copied[0] << ' ' << moved[0] << '\n';
    original = {7};
    std::cout << original[0] << '\n';
}
