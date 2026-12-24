# 操作系统教材示例

每个程序对应的讲解见各章末尾的“配套代码与延伸阅读”，课程目录见[这里](../index.html)。每个文件独立运行，不必把多个例子合并。
要求Python 3.10+，仅使用标准库。进入本目录的终端后执行：

    python 文件名.py

若有C++示例，要求C++17编译器，例如：

    g++ -std=c++17 -Wall -Wextra -pedantic 文件名.cpp -o demo.exe
    .\demo.exe

MSVC用户在Developer PowerShell中使用 cl /std:c++17 /EHsc /W4 /utf-8 文件名.cpp /Fe:demo.exe。
真实实验只创建本地线程、子进程与临时文件，按正文的生命周期规则清理。
系统命令是按需查阅的片段，不在此目录自动执行。不要关闭断言，断言用来验证教学预期。

| 章 | 程序 | 内容 |
| --- | --- | --- |
| 第 2 章 进程、线程与调度 | [process_pipe.py](process_pipe.py) | 通过管道把数据交给子进程，读回结果 |
| 第 2 章 进程、线程与调度 | [round_robin.py](round_robin.py) | 时间片为 2 的轮转调度模拟，打印执行轨迹与完成时间 |
| 第 2 章 进程、线程与调度 | [spawn_isolation.py](spawn_isolation.py) | spawn 方式创建子进程：内存不共享，入口必须受保护 |
| 第 2 章 进程、线程与调度 | [subprocess_timeout.py](subprocess_timeout.py) | 等待子进程时设置超时，并清理它 |
| 第 3 章 并发与同步 | [bounded_queue.py](bounded_queue.py) | 容量为 2 的 Queue：生产者—消费者，并用 None 通知结束 |
| 第 3 章 并发与同步 | [coroutines.py](coroutines.py) | asyncio.gather 并发运行三个协程 |
| 第 3 章 并发与同步 | [deadlock_model.py](deadlock_model.py) | 在“谁在等谁”的图中检测环路 |
| 第 3 章 并发与同步 | [locked_counter.py](locked_counter.py) | 4 个线程各加 1000 次，用锁保证结果为 4000 |
| 第 3 章 并发与同步 | [lost_update.py](lost_update.py) | 用固定的读写顺序重现“丢失更新” |
| 第 4 章 虚拟内存 | [fifo_anomaly.py](fifo_anomaly.py) | Belady 异常：FIFO 增加页框后缺页反而更多 |
| 第 4 章 虚拟内存 | [fragmentation.py](fragmentation.py) | 外部碎片（空闲总量够但不连续）与内部碎片（页内浪费） |
| 第 4 章 虚拟内存 | [mapped_file.py](mapped_file.py) | 用 mmap 把文件映射进内存并修改 |
| 第 4 章 虚拟内存 | [page_replacement.py](page_replacement.py) | 用 OrderedDict 实现 FIFO 与 LRU，统计缺页次数 |
| 第 4 章 虚拟内存 | [process_pages.py](process_pages.py) | 两个进程用各自的页表翻译同一个虚拟地址 |
| 第 4 章 虚拟内存 | [resource_budget.py](resource_budget.py) | 按内存预算估算数据加载工作进程数 |
| 第 5 章 文件系统与 I/O | [file_bytes.py](file_bytes.py) | 文本模式写入、二进制模式读回：文件就是字节序列 |
| 第 5 章 文件系统与 I/O | [recovery_model.py](recovery_model.py) | 重放日志：只有已提交的事务生效 |
| 第 5 章 文件系统与 I/O | [replace_config.py](replace_config.py) | 临时文件 + flush + fsync + os.replace，安全地替换配置文件 |
