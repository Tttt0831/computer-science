#include <algorithm>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <vector>
int main() {
    std::vector<int> scores = {90, 80};
    scores.push_back(100);
    std::sort(scores.begin(), scores.end());
    for (int score : scores) {
        std::cout << score << ' ';
    }
    std::cout << '\n';
    int total = std::accumulate(scores.begin(), scores.end(), 0);
    std::map<std::string, int> by_name = {{"Lin", 80}, {"Mei", 95}};
    auto found = by_name.find("Bo");
    std::cout << total << ' ' << (found == by_name.end()) << '\n';
    for (const auto& [name, score] : by_name) {
        std::cout << name << ':' << score << '\n';
    }
}
