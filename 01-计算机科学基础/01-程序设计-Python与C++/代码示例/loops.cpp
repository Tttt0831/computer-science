#include <iostream>
#include <vector>
int main() {
    std::vector<int> scores = {80, 90, 100};
    int total = 0;
    for (int score : scores) {
        total += score;
    }
    std::cout << total << ' '
              << static_cast<double>(total) / scores.size() << '\n';
    for (int i = 0; i < 3; ++i) {
        std::cout << i << '\n';
    }
}
