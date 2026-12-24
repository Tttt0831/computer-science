#include <algorithm>
#include <iostream>
int main() {
    int score = 0;
    if (!(std::cin >> score)) {
        std::cout << "invalid integer\n";
        return 0;
    }
    if (score < 0 || score > 100) {
        std::cout << "score must be between 0 and 100\n";
        return 0;
    }
    std::cout << "next score: " << std::min(score + 5, 100) << '\n';
}
