# 计算机网络教材示例

每个程序对应的讲解见各章末尾的“配套代码与延伸阅读”，课程目录见[这里](../index.html)。每个文件独立运行，不必把多个例子合并。
要求Python 3.10+，仅使用标准库。进入本目录的终端后执行：

    python 文件名.py

若有C++示例，要求C++17编译器，例如：

    g++ -std=c++17 -Wall -Wextra -pedantic 文件名.cpp -o demo.exe
    .\demo.exe

MSVC用户在Developer PowerShell中使用 cl /std:c++17 /EHsc /W4 /utf-8 文件名.cpp /Fe:demo.exe。
网络例子主要离线建模，loopback_tcp.py仅在127.0.0.1通信，不需外网。
系统命令是按需查阅的片段，不在此目录自动执行。不要关闭断言，断言用来验证教学预期。

| 章 | 程序 | 内容 |
| --- | --- | --- |
| 第 1 章 网络全景与分层 | [bandwidth_delay.py](bandwidth_delay.py) | 带宽时延积，以及窗口对吞吐量的上限 |
| 第 1 章 网络全景与分层 | [transfer_budget.py](transfer_budget.py) | 比特与字节：100 Mbps 链路的理想下载速度 |
| 第 2 章 应用层：HTTP 与 DNS | [cache_validation.py](cache_validation.py) | 条件请求：版本相同返回 304，不同返回 200 |
| 第 2 章 应用层：HTTP 与 DNS | [dns_cache.py](dns_cache.py) | 带 TTL 的 DNS 缓存，以及缓存未过期时的旧数据 |
| 第 2 章 应用层：HTTP 与 DNS | [http_content_length.py](http_content_length.py) | 字符数与字节数：Content-Length 以字节计 |
| 第 2 章 应用层：HTTP 与 DNS | [http_message.py](http_message.py) | 手工拼出 HTTP 响应，再按空行切分头部与正文 |
| 第 2 章 应用层：HTTP 与 DNS | [url_parts.py](url_parts.py) | 用 urlsplit 拆分 URL 的各个部分 |
| 第 3 章 传输层：TCP 与 UDP | [loopback_tcp.py](loopback_tcp.py) | 本机真实 TCP 连接：read_exact 与长度前缀协议 |
| 第 3 章 传输层：TCP 与 UDP | [sequence_ack.py](sequence_ack.py) | 累积确认：乱序到达的字节先缓存，按序交付 |
| 第 3 章 传输层：TCP 与 UDP | [stream_framing.py](stream_framing.py) | 2 字节长度前缀分帧，处理任意切分的字节流 |
| 第 4 章 网络层：IP 与路由 | [ip_addresses.py](ip_addresses.py) | 用 ipaddress 模块解析 IPv4 与 IPv6 地址 |
| 第 4 章 网络层：IP 与路由 | [longest_prefix.py](longest_prefix.py) | 在多条匹配的路由中选出最长前缀 |
| 第 4 章 网络层：IP 与路由 | [subnet.py](subnet.py) | 子网的网络地址、广播地址与可用主机 |
| 第 6 章 安全与实践：TLS 与排障 | [deadline_budget.py](deadline_budget.py) | 从总超时预算算出还能尝试几次 |
| 第 6 章 安全与实践：TLS 与排障 | [idempotency.py](idempotency.py) | 幂等键：重复请求返回同一结果，参数不同则拒绝 |
| 第 6 章 安全与实践：TLS 与排障 | [retry_schedule.py](retry_schedule.py) | 带上限的指数退避与全抖动 |
| 第 6 章 安全与实践：TLS 与排障 | [token_bucket.py](token_bucket.py) | 令牌桶：容量允许突发，速率限制长期平均 |
