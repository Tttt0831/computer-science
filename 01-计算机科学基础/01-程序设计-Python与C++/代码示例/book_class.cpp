#include <iostream>
#include <stdexcept>
#include <string>

class Book {
public:
    explicit Book(const std::string& title)
        : title_(title), borrowed_(false) {
        if (title_.empty()) {
            throw std::invalid_argument("empty title");
        }
    }
    const std::string& title() const { return title_; }
    bool borrowed() const { return borrowed_; }
    void borrow() {
        if (borrowed_) {
            throw std::logic_error("already borrowed");
        }
        borrowed_ = true;
    }
    void give_back() {
        if (!borrowed_) {
            throw std::logic_error("not borrowed");
        }
        borrowed_ = false;
    }
private:
    std::string title_;
    bool borrowed_;
};

int main() {
    Book first("Python");
    Book second("C++");
    first.borrow();
    std::cout << first.title() << ' ' << first.borrowed()
              << ' ' << second.borrowed() << '\n';
    try {
        first.borrow();
    } catch (const std::logic_error& error) {
        std::cout << error.what() << '\n';
    }
    first.give_back();
    std::cout << first.borrowed() << '\n';
}
