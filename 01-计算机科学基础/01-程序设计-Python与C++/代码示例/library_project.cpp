#include <cassert>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

bool blank(const std::string& text) {
    return text.find_first_not_of(" \t\r\n") == std::string::npos;
}
class Book {
public:
    explicit Book(const std::string& title) : title_(title) {
        if (blank(title)) { throw std::invalid_argument("empty title"); }
    }
    const std::string& title() const { return title_; }
    bool borrowed() const { return borrowed_; }
    void borrow() {
        if (borrowed_) { throw std::logic_error("already borrowed"); }
        borrowed_ = true;
    }
    void give_back() {
        if (!borrowed_) { throw std::logic_error("not borrowed"); }
        borrowed_ = false;
    }
private:
    std::string title_;
    bool borrowed_ = false;
};
class Library {
public:
    void add(const std::string& id, const std::string& title) {
        if (blank(id)) { throw std::invalid_argument("empty id"); }
        auto result = books_.try_emplace(id, title);
        if (!result.second) { throw std::invalid_argument("duplicate id"); }
    }
    std::string borrow(const std::string& id) {
        Book& book = find(id);
        book.borrow();
        return book.title();
    }
    std::string give_back(const std::string& id) {
        Book& book = find(id);
        book.give_back();
        return book.title();
    }
    bool is_borrowed(const std::string& id) const {
        auto position = books_.find(id);
        if (position == books_.end()) { throw std::invalid_argument("unknown id"); }
        return position->second.borrowed();
    }
private:
    Book& find(const std::string& id) {
        auto position = books_.find(id);
        if (position == books_.end()) { throw std::invalid_argument("unknown id"); }
        return position->second;
    }
    std::map<std::string, Book> books_;
};
class Sender {
public:
    virtual ~Sender() = default;
    virtual void send(const std::string& message) = 0;
};
class MemorySender : public Sender {
public:
    void send(const std::string& message) override { messages.push_back(message); }
    std::vector<std::string> messages;
};
class LoanService {
public:
    LoanService(Library& library, Sender& sender)
        : library_(library), sender_(sender) {}
    void borrow(const std::string& id) {
        auto title = library_.borrow(id);
        sender_.send("borrowed: " + title);
    }
    void give_back(const std::string& id) {
        auto title = library_.give_back(id);
        sender_.send("returned: " + title);
    }
private:
    Library& library_;
    Sender& sender_;
};
template <typename Operation>
void must_reject(Operation operation) {
    try { operation(); }
    catch (const std::logic_error&) { return; }
    throw std::runtime_error("operation should have failed");
}
int main() {
    Library library;
    library.add("B1", "Python");
    library.add("B2", "C++");
    MemorySender sender;
    LoanService service(library, sender);
    service.borrow("B1");
    assert(library.is_borrowed("B1"));
    assert(!library.is_borrowed("B2"));
    must_reject([&] { service.borrow("B1"); });
    must_reject([&] { service.borrow("missing"); });
    must_reject([&] { library.add("B1", "Other"); });
    assert(library.is_borrowed("B1"));
    assert(sender.messages.size() == 1);
    assert(sender.messages[0] == "borrowed: Python");
    service.give_back("B1");
    must_reject([&] { service.give_back("B1"); });
    assert(!library.is_borrowed("B1"));
    assert(sender.messages.size() == 2);
    assert(sender.messages[1] == "returned: Python");
    std::cout << "project checks passed\n";
    for (const auto& message : sender.messages) { std::cout << message << '\n'; }
}
