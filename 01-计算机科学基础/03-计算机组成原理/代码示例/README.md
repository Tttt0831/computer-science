# 计算机组成原理教材示例

每个程序对应的讲解见各章末尾的“配套代码与延伸阅读”，课程目录见[这里](../index.html)。每个文件独立运行，不必把多个例子合并。
要求Python 3.10+，仅使用标准库。进入本目录的终端后执行：

    python 文件名.py

若有C++示例，要求C++17编译器，例如：

    g++ -std=c++17 -Wall -Wextra -pedantic 文件名.cpp -o demo.exe
    .\demo.exe

MSVC用户在Developer PowerShell中使用 cl /std:c++17 /EHsc /W4 /utf-8 文件名.cpp /Fe:demo.exe。
模拟器输出教学状态，不测量本机硬件；位宽、缓存和时间参数均在正文说明。
系统命令是按需查阅的片段，不在此目录自动执行。不要关闭断言，断言用来验证教学预期。

| 章 | 程序 | 内容 |
| --- | --- | --- |
| 第 1 章 数据的表示 | [byte_order.py](byte_order.py) | 字节序 |
| 第 1 章 数据的表示 | [floating_point.py](floating_point.py) | 浮点数的精度 |
| 第 1 章 数据的表示 | [integer_ranges.cpp](integer_ranges.cpp) | 补码与整数范围 |
| 第 1 章 数据的表示 | [number_bases.py](number_bases.py) | 进制转换 |
| 第 1 章 数据的表示 | [twos_complement.py](twos_complement.py) | 补码与整数范围 |
| 第 2 章 数字逻辑：从门到 ALU | [binary_adder.py](binary_adder.py) | 用位运算模拟 8 位行波进位加法器 |
| 第 3 章 指令集与处理器 | [tiny_cpu.py](tiny_cpu.py) | 用 Python 实现的微型 CPU：取指、译码、执行 |
| 第 4 章 流水线与性能 | [amdahl.py](amdahl.py) | Amdahl 定律与加速上限 |
| 第 4 章 流水线与性能 | [benchmark_comparison.py](benchmark_comparison.py) | 怎样正确地做一次基准测试：多次运行、取中位数 |
| 第 4 章 流水线与性能 | [branch_model.py](branch_model.py) | 1 位预测器与预测失败代价的模型 |
| 第 4 章 流水线与性能 | [cpu_time.py](cpu_time.py) | 用性能公式计算 CPU 时间 |
| 第 5 章 存储层次与缓存 | [address_translation.py](address_translation.py) | 用页表把虚拟地址翻译成物理地址 |
| 第 5 章 存储层次与缓存 | [cache_model.py](cache_model.py) | 直接映射缓存的最小模拟器，输出命中 / 缺失序列 |
| 第 5 章 存储层次与缓存 | [locality.py](locality.py) | 按行与按列访问一个二维数组时的缺失次数 |
| 第 6 章 并行与加速器 | [partition.py](partition.py) | 把数据均匀划分给多个工作者，分别求和后合并 |
| 第 6 章 并行与加速器 | [roofline.py](roofline.py) | 用 Roofline 公式计算不同算术强度下的性能上限 |
