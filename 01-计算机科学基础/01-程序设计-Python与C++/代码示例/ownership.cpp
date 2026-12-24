#include <iostream>
#include <memory>
#include <utility>
int main() {
    auto first = std::make_unique<int>(7);
    int* borrowed = first.get();
    std::cout << *borrowed << '\n';
    auto second = std::move(first);
    std::cout << (first == nullptr) << ' ' << *second << '\n';
    second.reset();
    // borrowed now dangles: never dereference it.
    auto owner = std::make_shared<int>(9);
    std::weak_ptr<int> observer = owner;
    {
        auto another = owner;
        std::cout << owner.use_count() << '\n';
    }
    owner.reset();
    std::cout << observer.expired() << '\n';
}
