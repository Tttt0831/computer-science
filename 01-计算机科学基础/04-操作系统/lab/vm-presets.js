/* 虚拟内存试验台：每个版本的场景（脚本 + 初始配置）。 */
(function () {
  "use strict";
  // 分页版本共用的两个进程：代码页 0（只读）、数据页 2、栈页 15
  const regs3 = [{ vpn: 0, kind: "code" }, { vpn: 2, kind: "data", w: 1 }, { vpn: 15, kind: "stack", w: 1 }];
  const twoProcs = { A: { regions: regs3, frames: { 0: 3, 2: 6, 15: 1 } }, B: { regions: regs3, frames: { 0: 5, 2: 2, 15: 7 } } };

  window.VM_PRESETS = {
    0: [{
      title: "两个程序同时运行",
      cfg: { procs: { A: {}, B: {} }, intro: "两个程序 A 和 B 轮流运行，它们都直接使用物理地址。物理内存的前 16 字节（0x00–0x0F）是操作系统内核。" },
      src: `A W 0x24 11   ; A 把 11 存到地址 0x24
B W 0x24 22   ; B 恰好也用 0x24
A R 0x24      ; A 读回来，以为还是 11
B W 0x08 99   ; B 写错了地址`
    }],
    1: [{
      title: "隔离与越界",
      cfg: { procs: { A: { base: 0x10, bound: 0x30 }, B: { base: 0x40, bound: 0x30 } }, intro: "A 装在物理地址 0x10 起的 48 字节，B 装在 0x40 起的 48 字节。两个程序都以为自己的地址从 0 开始。" },
      src: `A W 0x24 11   ; A 的 0x24
B W 0x24 22   ; B 的 0x24：同一个虚拟地址
A R 0x24      ; 这回读到的是什么？
B W 0x40 99   ; B 访问了 64 号地址`
    }, {
      title: "外部碎片",
      cfg: { procs: { A: { base: 0x10, bound: 0x10 }, B: { base: 0x20, bound: 0x30 } }, intro: "A 占 0x10–0x1F（16 字节），B 占 0x20–0x4F（48 字节），0x50–0x7F 空闲。新进程 C 需要 64 字节。" },
      src: `exit A        ; A 结束，空出 16 字节
start C 64    ; 空闲一共 64 字节，装得下吗？
start C 40    ; 换成 40 字节试试
C W 0x10 7`
    }],
    2: [{
      title: "页表：隔离、保护、段错误",
      cfg: { procs: twoProcs, intro: "A 和 B 各有一张页表。它们都用了虚拟页 0（代码）、2（数据）、15（栈），但映射到不同的页框。页框 4 空闲。" },
      src: `A W 0x24 11   ; 数据页
B W 0x24 22   ; 同一个虚拟地址
A R 0x24      ; A 读回来
A W 0xF8 5    ; 栈在地址空间的顶端
B W 0x03 7    ; B 往代码页里写
A R 0x40      ; 第 4 页没有分配`
    }],
    3: [{
      title: "局部性与进程切换",
      cfg: { procs: twoProcs, intro: "和上一版相同的两个进程。注意统计里“实际访问内存”的次数，对比上一版每次访存都要多查一次页表。" },
      src: `A R 0x05      ; 取指令
A R 0x06
A R 0x07
A W 0x24 1    ; 数据
A W 0x25 2
A R 0x08
B R 0x05      ; 切换到 B
B W 0x24 3
B R 0x06
A R 0x09      ; 切换回 A
A R 0x26`
    }, {
      title: "顺序读一个数组",
      cfg: { procs: { A: twoProcs.A }, intro: "进程 A 依次读数据页里的 8 个字节。" },
      src: `A R 0x20
A R 0x21
A R 0x22
A R 0x23
A R 0x24
A R 0x25
A R 0x26
A R 0x27`
    }],
    4: [{
      title: "程序刚启动",
      cfg: {
        procs: { A: { regions: [{ vpn: 0, kind: "code" }, { vpn: 1, kind: "code" }, { vpn: 2, kind: "data", w: 1 }, { vpn: 3, kind: "data", w: 1 }, { vpn: 4, kind: "data", w: 1 }, { vpn: 5, kind: "data", w: 1 }, { vpn: 15, kind: "stack", w: 1 }] } },
        intro: "进程 A 刚刚创建：页表里 7 页都有效（代码 2 页、数据 4 页、栈 1 页），但<b>一页都还没有装入内存</b>。代码在磁盘上的程序文件里。"
      },
      src: `A R 0x05      ; 取第一条指令
A R 0x06      ; 下一条指令，同一页
A W 0x24 11   ; 第一次用数据页
A W 0xF0 3    ; 第一次用栈
A R 0x14      ; 跳到代码页 1
A R 0x24`
    }],
    5: [{
      title: "只有 4 个页框",
      cfg: {
        procs: { A: { regions: [{ vpn: 0, kind: "code" }, { vpn: 2, kind: "data", w: 1 }, { vpn: 3, kind: "data", w: 1 }, { vpn: 4, kind: "data", w: 1 }, { vpn: 5, kind: "data", w: 1 }] } },
        reserved: [5, 6, 7],
        intro: "页框 5–7 被别的进程占着，A 只能用页框 1–4。A 要用到 5 个页（代码页 0、数据页 2–5），总有一个装不下。"
      },
      src: `A R 0x05      ; 代码页 0
A W 0x24 11   ; 数据页 2
A W 0x35 22   ; 数据页 3
A R 0x44      ; 数据页 4：四个页框用满了
A R 0x06      ; 又用到代码页 0
A R 0x58      ; 数据页 5：必须腾出一个页框
A R 0x07      ; 代码页 0
A R 0x24      ; 数据页 2：之前写的 11 还在吗？`
    }]
  };
})();
