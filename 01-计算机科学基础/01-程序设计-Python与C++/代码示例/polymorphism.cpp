#include <iostream>
#include <string>
class Sender {
public:
    virtual ~Sender() = default;
    virtual void send(const std::string& message) = 0;
};
class ConsoleSender : public Sender {
public:
    void send(const std::string& message) override {
        std::cout << "notice: " << message << '\n';
    }
};
class Reminder {
public:
    explicit Reminder(Sender& sender) : sender_(sender) {}
    void remind(const std::string& title) {
        sender_.send("Return " + title);
    }
private:
    Sender& sender_;
};
int main() {
    ConsoleSender sender;
    Reminder reminder(sender);
    reminder.remind("Python");
}
