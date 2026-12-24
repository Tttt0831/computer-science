#include <algorithm>
#include <iostream>
bool is_valid(int score) {
    return score >= 0 && score <= 100;
}
int add_bonus(int score, int bonus = 5) {
    int updated = score + bonus;
    return std::min(updated, 100);
}
int main() {
    int original = 80;
    int result = add_bonus(original);
    std::cout << is_valid(original) << ' ' << result << ' ' << original << '\n';
    std::cout << add_bonus(98, 10) << '\n';
}
