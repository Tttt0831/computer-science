#include <iostream>
#include <map>
#include <optional>
#include <string>
enum class Status { Available, Borrowed };
std::string describe(Status status) {
    return status == Status::Available ? "available" : "borrowed";
}
std::string describe(int count) { return "count=" + std::to_string(count); }
std::optional<int> lookup(const std::map<std::string, int>& scores,
                          const std::string& name) {
    auto position = scores.find(name);
    if (position == scores.end()) { return std::nullopt; }
    return position->second;
}
int main() {
    std::map<std::string, int> scores = {{"Lin", 0}};
    auto found = lookup(scores, "Lin");
    if (found.has_value()) { std::cout << found.value() << '\n'; }
    std::cout << lookup(scores, "Bo").value_or(-1) << '\n';
    std::cout << describe(Status::Available) << ' ' << describe(2) << '\n';
}
