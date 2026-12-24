#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cout << "usage: file_formats.exe NEW_OUTPUT_PATH\n";
        return 0;
    }
    try {
        std::filesystem::path output_path(argv[1]);
        if (std::filesystem::exists(output_path)) {
            throw std::runtime_error("choose a new path");
        }
        std::istringstream config("2 2");
        int width = 0, height = 0;
        if (!(config >> width >> height) || width != 2 || height != 2) {
            throw std::runtime_error("invalid demo dimensions");
        }
        std::array<unsigned char, 4> pixels = {0, 85, 170, 255};
        std::ofstream file(output_path, std::ios::binary);
        if (!file) { throw std::runtime_error("open failed"); }
        file << "P5\n" << width << ' ' << height << "\n255\n";
        for (unsigned char pixel : pixels) {
            file.put(static_cast<char>(pixel));
        }
        file.close();
        if (!file) { throw std::runtime_error("write failed"); }
        std::cout << "wrote 2x2 PGM\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
