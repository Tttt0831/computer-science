#include <iostream>
#include <string>
int main() {
    int score = 80;
    const int bonus = 5;
    score += bonus;
    double average = score / 2.0;
    std::string name = "Lin";
    bool passed = score >= 60;
    std::cout << name << ' ' << score << ' '
              << average << ' ' << passed << '\n';
}
