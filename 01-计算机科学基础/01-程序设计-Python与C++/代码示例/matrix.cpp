#include <cassert>
#include <iostream>
#include <stdexcept>
#include <vector>
using Matrix = std::vector<std::vector<int>>;
void validate(const Matrix& matrix) {
    if (matrix.empty() || matrix[0].empty()) {
        throw std::invalid_argument("empty matrix");
    }
    for (const auto& row : matrix) {
        if (row.size() != matrix[0].size()) {
            throw std::invalid_argument("ragged matrix");
        }
    }
}
Matrix matmul(const Matrix& left, const Matrix& right) {
    validate(left);
    validate(right);
    if (left[0].size() != right.size()) {
        throw std::invalid_argument("incompatible shapes");
    }
    Matrix output(left.size(), std::vector<int>(right[0].size(), 0));
    for (std::size_t i = 0; i < left.size(); ++i) {
        for (std::size_t j = 0; j < right[0].size(); ++j) {
            for (std::size_t k = 0; k < right.size(); ++k) {
                output[i][j] += left[i][k] * right[k][j];
            }
        }
    }
    return output;
}
int main() {
    auto result = matmul({{1, 2, 3}, {4, 5, 6}}, {{7, 8}, {9, 10}, {11, 12}});
    assert((result == Matrix{{58, 64}, {139, 154}}));
    for (const auto& row : result) {
        std::cout << row[0] << ' ' << row[1] << '\n';
    }
}
