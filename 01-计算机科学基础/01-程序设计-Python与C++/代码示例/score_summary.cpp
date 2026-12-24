#include <iostream>
#include <vector>
int main() {
    std::vector<int> scores = {80, -1, 100, 120};
    int total = 0;
    int count = 0;
    for (int score : scores) {
        if (score >= 0 && score <= 100) {
            total += score;
            ++count;
        }
    }
    if (count == 0) {
        std::cout << "no valid scores\n";
    } else {
        double average = static_cast<double>(total) / count;
        std::cout << count << ' ' << total << ' ' << average << '\n';
    }
}
