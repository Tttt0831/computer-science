# 数据结构与算法教材示例

每个程序对应的讲解见各章末尾的“配套代码与延伸阅读”，课程目录见[这里](../index.html)。每个文件独立运行，不必把多个例子合并。
要求Python 3.10+，仅使用标准库。进入本目录的终端后执行：

    python 文件名.py

若有C++示例，要求C++17编译器，例如：

    g++ -std=c++17 -Wall -Wextra -pedantic 文件名.cpp -o demo.exe
    .\demo.exe

MSVC用户在Developer PowerShell中使用 cl /std:c++17 /EHsc /W4 /utf-8 文件名.cpp /Fe:demo.exe。
算法示例以给定输入验证结果与增长规律，不把一次运行当成普遍性能结论。
系统命令是按需查阅的片段，不在此目录自动执行。不要关闭断言，断言用来验证教学预期。

| 章 | 程序 | 内容 |
| --- | --- | --- |
| 第 1 章 算法分析：复杂度与正确性 | [first_index.cpp](first_index.cpp) | 规格、边界与测试 |
| 第 1 章 算法分析：复杂度与正确性 | [first_index.py](first_index.py) | 规格、边界与测试 |
| 第 1 章 算法分析：复杂度与正确性 | [recursion.py](recursion.py) | 递归与递归深度 |
| 第 2 章 线性结构与哈希表 | [frequency.py](frequency.py) | 用字典计数 |
| 第 2 章 线性结构与哈希表 | [linked_reverse.py](linked_reverse.py) | 链表反转 |
| 第 2 章 线性结构与哈希表 | [lru_cache.py](lru_cache.py) | LRU 缓存 |
| 第 2 章 线性结构与哈希表 | [stack_queue.py](stack_queue.py) | 栈与队列 |
| 第 3 章 排序与查找 | [binary_search.py](binary_search.py) | 半开区间的 lower_bound |
| 第 3 章 排序与查找 | [insertion_sort.py](insertion_sort.py) | 三种排序 |
| 第 3 章 排序与查找 | [merge_sort.py](merge_sort.py) | 三种排序 |
| 第 3 章 排序与查找 | [quick_sort.py](quick_sort.py) | 三种排序 |
| 第 3 章 排序与查找 | [standard_search.cpp](standard_search.cpp) | C++ 的 sort、lower_bound 与迭代器区间 |
| 第 3 章 排序与查找 | [two_pointers.py](two_pointers.py) | 双指针 |
| 第 4 章 树与优先队列 | [batches.py](batches.py) | 分批处理数据流，控制内存 |
| 第 4 章 树与优先队列 | [priority_queue.py](priority_queue.py) | heapq 与优先队列 |
| 第 4 章 树与优先队列 | [top_k.cpp](top_k.cpp) | Top-K |
| 第 4 章 树与优先队列 | [top_k.py](top_k.py) | Top-K |
| 第 4 章 树与优先队列 | [tree_traversal.py](tree_traversal.py) | 四种遍历 |
| 第 5 章 图算法 | [bfs.py](bfs.py) | BFS 与路径还原 |
| 第 5 章 图算法 | [dijkstra.py](dijkstra.py) | Dijkstra |
| 第 5 章 图算法 | [minimum_spanning_tree.py](minimum_spanning_tree.py) | Kruskal 与并查集 |
| 第 5 章 图算法 | [topological.py](topological.py) | 拓扑排序 |
| 第 6 章 算法设计范式 | [backtracking.py](backtracking.py) | 回溯 |
| 第 6 章 算法设计范式 | [dynamic_programming.py](dynamic_programming.py) | 动态规划：找零 |
| 第 6 章 算法设计范式 | [intervals.py](intervals.py) | 贪心：区间选择 |
| 第 6 章 算法设计范式 | [minimum_coins.cpp](minimum_coins.cpp) | 动态规划：找零 |
