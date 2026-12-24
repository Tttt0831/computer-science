#include <iostream>
#include <string>
class Trace {
public:
    explicit Trace(const std::string& name) : name_(name) {
        std::cout << "construct " << name_ << '\n';
    }
    ~Trace() { std::cout << "destroy " << name_ << '\n'; }
private:
    std::string name_;
};
int main() {
    Trace outer("outer");
    {
        Trace inner("inner");
        std::cout << "inside\n";
    }
    std::cout << "outside\n";
}
