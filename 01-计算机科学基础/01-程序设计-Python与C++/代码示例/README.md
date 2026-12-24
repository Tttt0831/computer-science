# 程序设计教材代码示例

这些文件由教材内容源生成。修改教材时应修改 学习辅助/site_builder/content/programming_textbook，再重新生成页面。

每个文件都是独立完整程序。完整解释、预期输出与练习请从 [课程目录](../index.html) 进入对应小节。

在这个目录打开终端，Python 示例用 `python 文件名.py` 运行。要求 Python 3.10+，仅使用标准库。

C++ 示例要求支持 C++17 的编译器。每次只编译一个文件，例如：

```powershell
g++ -std=c++17 -Wall -Wextra -pedantic library_project.cpp -o library_project.exe
.\library_project.exe
```

MSVC 用户应在 Developer PowerShell 中运行：

```powershell
cl /std:c++17 /EHsc /W4 /utf-8 library_project.cpp /Fe:library_project.exe
.\library_project.exe
```

计时实验可给 GCC 添加 -O2，或给 MSVC 添加 /O2。不要关闭断言；计时数值随机器与运行状态变化。
运行 input_score 示例后需输入一个分数再按回车；sum_squares.cpp 需输入 10000。
file_formats.cpp 无参数显示用法，附加一个不存在的新路径可创建 PGM。
scores.py 演示直接运行与导入；第四章的 app.py、C++ 多文件示例按正文中的片段另存为多个文件。

| 章 | 程序 | 内容 | 输入说明 |
| --- | --- | --- | --- |
| 第 1 章 程序是怎样运行的 | [branches.py](branches.py) | 分支与循环（均有 .cpp 对照） | 无需键盘输入 |
| 第 1 章 程序是怎样运行的 | [hello.cpp](hello.cpp) | 第一个程序，确认环境可用 | 无需键盘输入 |
| 第 1 章 程序是怎样运行的 | [hello.py](hello.py) | 第一个程序，确认环境可用 | 无需键盘输入 |
| 第 1 章 程序是怎样运行的 | [input_score.cpp](input_score.cpp) | 输入的转换与校验 | 85 |
| 第 1 章 程序是怎样运行的 | [input_score.py](input_score.py) | 输入的转换与校验 | 85 |
| 第 1 章 程序是怎样运行的 | [loops.py](loops.py) | 分支与循环（均有 .cpp 对照） | 无需键盘输入 |
| 第 1 章 程序是怎样运行的 | [variables.cpp](variables.cpp) | 类型、溢出与浮点精度 | 无需键盘输入 |
| 第 1 章 程序是怎样运行的 | [variables.py](variables.py) | 类型、溢出与浮点精度 | 无需键盘输入 |
| 第 1 章 程序是怎样运行的 | [while_loop.py](while_loop.py) | 分支与循环（均有 .cpp 对照） | 无需键盘输入 |
| 第 2 章 函数与抽象 | [decorators.py](decorators.py) | 闭包与装饰器 | 无需键盘输入 |
| 第 2 章 函数与抽象 | [functions.cpp](functions.cpp) | 函数定义、参数传递与返回值 | 无需键盘输入 |
| 第 2 章 函数与抽象 | [functions.py](functions.py) | 函数定义、参数传递与返回值 | 无需键盘输入 |
| 第 3 章 组织数据：容器 | [cpp_containers.cpp](cpp_containers.cpp) | vector、map、unordered_map 与标准算法 | 无需键盘输入 |
| 第 3 章 组织数据：容器 | [generators.py](generators.py) | 迭代器与生成器 | 无需键盘输入 |
| 第 3 章 组织数据：容器 | [mapping.py](mapping.py) | dict 与 set | 无需键盘输入 |
| 第 3 章 组织数据：容器 | [sequences.py](sequences.py) | 列表、元组、字符串与切片 | 无需键盘输入 |
| 第 4 章 内存模型：对象、引用与生命周期 | [copies.py](copies.py) | 赋值、浅拷贝、深拷贝的对象图验证 | 无需键盘输入 |
| 第 4 章 内存模型：对象、引用与生命周期 | [lifetime.cpp](lifetime.cpp) | 值、引用、指针与生命周期 | 无需键盘输入 |
| 第 4 章 内存模型：对象、引用与生命周期 | [managed_file.py](managed_file.py) | Python 的 with 与上下文管理器 | 无需键盘输入 |
| 第 4 章 内存模型：对象、引用与生命周期 | [move.cpp](move.cpp) | 智能指针与移动语义 | 无需键盘输入 |
| 第 4 章 内存模型：对象、引用与生命周期 | [ownership.cpp](ownership.cpp) | 智能指针与移动语义 | 无需键盘输入 |
| 第 4 章 内存模型：对象、引用与生命周期 | [references.cpp](references.cpp) | 值、引用、指针与生命周期 | 无需键盘输入 |
| 第 5 章 面向对象与泛型 | [book_class.cpp](book_class.cpp) | 类、封装与不变量 | 无需键盘输入 |
| 第 5 章 面向对象与泛型 | [book_class.py](book_class.py) | 类、封装与不变量 | 无需键盘输入 |
| 第 5 章 面向对象与泛型 | [composition.py](composition.py) | 组合与继承 | 无需键盘输入 |
| 第 5 章 面向对象与泛型 | [library_project.cpp](library_project.cpp) | 综合项目：一个小型图书馆系统 | 无需键盘输入 |
| 第 5 章 面向对象与泛型 | [library_project.py](library_project.py) | 综合项目：一个小型图书馆系统 | 无需键盘输入 |
| 第 5 章 面向对象与泛型 | [operators.py](operators.py) | 特殊方法与 std::optional | 无需键盘输入 |
| 第 5 章 面向对象与泛型 | [optional.cpp](optional.cpp) | 特殊方法与 std::optional | 无需键盘输入 |
| 第 5 章 面向对象与泛型 | [polymorphism.cpp](polymorphism.cpp) | 虚函数与模板 | 无需键盘输入 |
| 第 5 章 面向对象与泛型 | [python_inheritance.py](python_inheritance.py) | 组合与继承 | 无需键盘输入 |
| 第 5 章 面向对象与泛型 | [templates.cpp](templates.cpp) | 虚函数与模板 | 无需键盘输入 |
| 第 6 章 工程化：让程序可靠 | [file_formats.cpp](file_formats.cpp) | 综合练习：矩阵运算、JSON 与二进制文件 | 无参数看用法；附加一个新路径可写出 PGM |
| 第 6 章 工程化：让程序可靠 | [file_formats.py](file_formats.py) | 综合练习：矩阵运算、JSON 与二进制文件 | 无需键盘输入 |
| 第 6 章 工程化：让程序可靠 | [matrix.cpp](matrix.cpp) | 综合练习：矩阵运算、JSON 与二进制文件 | 无需键盘输入 |
| 第 6 章 工程化：让程序可靠 | [matrix.py](matrix.py) | 综合练习：矩阵运算、JSON 与二进制文件 | 无需键盘输入 |
| 第 6 章 工程化：让程序可靠 | [measure.py](measure.py) | 计时与剖析 | 无需键盘输入 |
| 第 6 章 工程化：让程序可靠 | [python_tools.py](python_tools.py) | 计时与剖析 | 无需键盘输入 |
| 第 6 章 工程化：让程序可靠 | [score_logging.py](score_logging.py) | logging 的配置与级别 | 无需键盘输入 |
| 第 6 章 工程化：让程序可靠 | [test_scores.py](test_scores.py) | pytest 测试示例 | 无需键盘输入 |
| 第 6 章 工程化：让程序可靠 | [typed_scores.py](typed_scores.py) | 类型注解与静态检查 | 无需键盘输入 |
| — | [bindings.py](bindings.py) | 补充示例（正文未直接引用） | 无需键盘输入 |
| — | [branches.cpp](branches.cpp) | 补充示例（正文未直接引用） | 无需键盘输入 |
| — | [loops.cpp](loops.cpp) | 补充示例（正文未直接引用） | 无需键盘输入 |
| — | [score_summary.cpp](score_summary.cpp) | 补充示例（正文未直接引用） | 无需键盘输入 |
| — | [score_summary.py](score_summary.py) | 补充示例（正文未直接引用） | 无需键盘输入 |
| — | [scores.py](scores.py) | 补充示例（正文未直接引用） | 无需键盘输入 |
| — | [sum_squares.cpp](sum_squares.cpp) | 补充示例（正文未直接引用） | 10000 |
| — | [sum_squares.py](sum_squares.py) | 补充示例（正文未直接引用） | 无需键盘输入 |
