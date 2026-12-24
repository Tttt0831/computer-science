#include <iostream>
int main() {
    int score = 75;
    if (score < 0 || score > 100) {
        std::cout << "invalid\n";
    } else if (score >= 90) {
        std::cout << "excellent\n";
    } else if (score >= 60) {
        std::cout << "passed\n";
    } else {
        std::cout << "retry\n";
    }
}
