#include <cassert>
#include <cstdint>
#include <iostream>
int main() {
    std::uint8_t value = 255;
    value = static_cast<std::uint8_t>(value + 1);
    long long product = 1LL * 50000 * 50000;
    assert(value == 0);
    assert(product == 2500000000LL);
    std::cout << static_cast<unsigned>(value) << ' ' << product << '\n';
}
