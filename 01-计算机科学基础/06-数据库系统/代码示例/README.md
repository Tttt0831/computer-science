# 数据库系统教材示例

每个程序对应的讲解见各章末尾的“配套代码与延伸阅读”，课程目录见[这里](../index.html)。每个文件独立运行，不必把多个例子合并。
要求Python 3.10+，仅使用标准库。进入本目录的终端后执行：

    python 文件名.py

若有C++示例，要求C++17编译器，例如：

    g++ -std=c++17 -Wall -Wextra -pedantic 文件名.cpp -o demo.exe
    .\demo.exe

MSVC用户在Developer PowerShell中使用 cl /std:c++17 /EHsc /W4 /utf-8 文件名.cpp /Fe:demo.exe。
SQL实验通过Python自带sqlite3执行，只使用独立内存库或新建临时目录，不连接你的现有数据库。语句与Python包装的职责在正文说明。
系统命令是按需查阅的片段，不在此目录自动执行。不要关闭断言，断言用来验证教学预期。

| 章 | 程序 | 内容 |
| --- | --- | --- |
| 第 1 章 关系模型与 SQL | [database_constraints.py](database_constraints.py) | NOT NULL、CHECK 与外键拒绝非法数据 |
| 第 1 章 关系模型与 SQL | [filter_sort.py](filter_sort.py) | WHERE、ORDER BY 与 LIMIT；排序键要写全 |
| 第 1 章 关系模型与 SQL | [first_database.py](first_database.py) | 用 Python 自带的 sqlite3 建表、插入、查询 |
| 第 1 章 关系模型与 SQL | [group_aggregate.py](group_aggregate.py) | GROUP BY 与 HAVING |
| 第 1 章 关系模型与 SQL | [joins_subquery.py](joins_subquery.py) | LEFT JOIN 计数与 NOT EXISTS 反连接 |
| 第 1 章 关系模型与 SQL | [null_semantics.py](null_semantics.py) | COUNT(*)、COUNT(列)、AVG 与 = NULL、IS NULL |
| 第 1 章 关系模型与 SQL | [safe_updates.py](safe_updates.py) | 参数绑定、UPDATE 与 DELETE |
| 第 1 章 关系模型与 SQL | [split_leakage.py](split_leakage.py) | 用 GROUP BY + HAVING 检查训练 / 测试数据泄漏 |
| 第 2 章 数据库设计与范式 | [experiment_registry.py](experiment_registry.py) | 一个完整的小设计：外键、CHECK 约束表达状态规则、事务中的合法状态转移 |
| 第 2 章 数据库设计与范式 | [schema_migration.py](schema_migration.py) | 在事务中加列、回填旧数据并记录模式版本 |
| 第 3 章 存储与索引 | [column_layout.py](column_layout.py) | 同一批数据的行布局与列布局 |
| 第 3 章 存储与索引 | [index_range_model.py](index_range_model.py) | 在有序的（键，行号）列表上用二分查找截取范围，模拟索引范围扫描 |
| 第 3 章 存储与索引 | [keyset_pagination.py](keyset_pagination.py) | 游标式分页：用上一页的最后一行定位下一页 |
| 第 4 章 查询处理与优化 | [hash_join_model.py](hash_join_model.py) | 哈希连接的建表与探测，与嵌套循环的结果对照 |
| 第 4 章 查询处理与优化 | [query_plan.py](query_plan.py) | 在复合索引上查询，并取出 SQLite 的 EXPLAIN QUERY PLAN |
| 第 5 章 事务与并发控制 | [snapshot_read.py](snapshot_read.py) | SQLite WAL 模式下，读事务看到的是开始时的快照 |
| 第 5 章 事务与并发控制 | [transaction_rollback.py](transaction_rollback.py) | 违反约束的转账整体回滚，成功的转账整体提交 |
| 第 5 章 事务与并发控制 | [writer_conflict.py](writer_conflict.py) | SQLite 同一时间只允许一个写事务，第二个写者被拒绝 |
| 第 6 章 恢复、复制与 NoSQL | [backup_restore.py](backup_restore.py) | SQLite 在线备份，并对副本做完整性检查 |
| 第 6 章 恢复、复制与 NoSQL | [dataset_manifest.py](dataset_manifest.py) | 用内容摘要校验两份数据是否一致，与记录顺序无关 |
| 第 6 章 恢复、复制与 NoSQL | [document_version.py](document_version.py) | 文档模型的模式演进：按 schema_version 升级旧文档 |
| 第 6 章 恢复、复制与 NoSQL | [key_value_expiry.py](key_value_expiry.py) | 带过期时间的键值存储 |
| 第 6 章 恢复、复制与 NoSQL | [retrieval_recall.py](retrieval_recall.py) | 用 recall@k 比较近似检索与精确检索 |
| 第 6 章 恢复、复制与 NoSQL | [vector_search.py](vector_search.py) | 余弦相似度的精确向量搜索 |
