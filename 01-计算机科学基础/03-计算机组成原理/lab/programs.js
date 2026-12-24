/* 试验台预置程序。CPU.def(编号, 最低版本, 标题, 源程序) */
(function () {
  const d = CPU.def;

  d("v1-add", 1, "3 + 4", `
; 3 + 4：算出来，存起来，再输出
        LOAD  [x]      ; A ← 内存[x]
        ADD   [y]      ; A ← A + 内存[y]
        STORE [z]      ; 内存[z] ← A
        OUT            ; 输出 A
        HALT
x:      .word 3
y:      .word 4
z:      .word 0
`);

  d("v1-expr", 1, "(a + b) − (c + d)：只有一个累加器", `
; (a + b) − (c + d)，机器里只有一个累加器 A
        LOAD  [c]
        ADD   [d]      ; A = c + d
        STORE [t]      ; A 马上要被占用：先存到临时单元 t
        LOAD  [a]
        ADD   [b]      ; A = a + b
        SUB   [t]      ; 再把 c + d 从内存取回来
        STORE [r]
        OUT
        HALT
a:      .word 5
b:      .word 9
c:      .word 2
d:      .word 4
t:      .word 0
r:      .word 0
`);

  d("v2-expr", 2, "(a + b) − (c + d)：用寄存器组", `
; 同一个算式，这次中间结果留在寄存器里
        LOAD R0, [a]
        ADD  R0, [b]   ; R0 = a + b
        LOAD R1, [c]
        ADD  R1, [d]   ; R1 = c + d，不用存回内存
        SUB  R0, R1    ; 寄存器之间相减，不访存
        OUT  R0
        HALT
a:      .word 5
b:      .word 9
c:      .word 2
d:      .word 4
`);

  d("v2-x10", 2, "x × 10：寄存器与立即数", `
; x × 10 = x × 8 + x × 2，全部在寄存器里完成
        LOAD R0, [x]
        ADD  R0, R0    ; R0 = 2x
        MOV  R1, R0    ; R1 = 2x，留着待会儿用
        ADD  R0, R0    ; R0 = 4x
        ADD  R0, R0    ; R0 = 8x
        ADD  R0, R1    ; R0 = 8x + 2x = 10x
        LDI  R2, #5    ; 立即数：常数直接写在指令里
        ADD  R0, R2    ; 再加 5
        OUT  R0
        HALT
x:      .word 7
`);

  d("v3-sum", 3, "1 + 2 + … + n（循环）", `
; 1 + 2 + … + n
        LDI  R0, #0    ; 和
        LOAD R1, [n]   ; 计数器 i = n
loop:   ADD  R0, R1    ; 和 += i
        ADDI R1, #-1   ; i −= 1，同时更新标志 Z
        JNZ  loop      ; i ≠ 0：跳回 loop
        OUT  R0
        HALT
n:      .word 5
`);

  d("v3-sum0", 3, "1 + … + n（先检查 n = 0）", `
; 修正版：循环之前先判断 n 是不是 0
        LDI  R0, #0
        LOAD R1, [n]   ; LOAD 也会更新 Z
        JZ   done      ; n = 0：一次也不循环
loop:   ADD  R0, R1
        ADDI R1, #-1
        JNZ  loop
done:   OUT  R0
        HALT
n:      .word 0
`);

  d("v3-max", 3, "max(a, b)（判断）", `
; 输出 a、b 中较大的一个
        LOAD R0, [a]
        LOAD R1, [b]
        CMP  R0, R1    ; 计算 a − b，只设置标志
        JN   use_b     ; 结果为负 ⇒ a < b
        OUT  R0
        HALT
use_b:  OUT  R1
        HALT
a:      .word 17
b:      .word 42
`);

  d("v3-mul", 3, "a × b（重复加法）", `
; 没有乘法器：把 a 连加 b 次
        LDI  R0, #0
        LOAD R1, [a]
        LOAD R2, [b]   ; 同时设置 Z
        JZ   done
loop:   ADD  R0, R1
        ADDI R2, #-1
        JNZ  loop
done:   OUT  R0
        HALT
a:      .word 6
b:      .word 7
`);

  d("v4-arrsum", 4, "数组求和（指针）", `
; 数组求和：地址放在寄存器里，每次加 1
        LDI  R0, #0    ; 和
        LDI  R1, #arr  ; R1 = 数组的起始地址（指针）
        LOAD R2, [len] ; 还剩几个
loop:   LDR  R3, [R1]  ; R3 ← 内存[R1]
        ADD  R0, R3
        ADDI R1, #1    ; 指针后移一格
        ADDI R2, #-1
        JNZ  loop
        OUT  R0
        HALT
len:    .word 5
arr:    .word 3, 1, 4, 1, 5
`);

  d("v4-max", 4, "数组最大值", `
; 找数组里的最大值
        LDI  R1, #arr
        LOAD R2, [len]
        LDR  R0, [R1]  ; 先假设第一个最大
loop:   ADDI R2, #-1
        JZ   done
        ADDI R1, #1
        LDR  R3, [R1]
        CMP  R0, R3
        JN   take      ; R0 < R3 ⇒ 换成 R3
        JMP  loop
take:   MOV  R0, R3
        JMP  loop
done:   OUT  R0
        HALT
len:    .word 6
arr:    .word 7, 19, 3, 25, 11, 8
`);

  d("v4-copy", 4, "复制数组（LDR + STR）", `
; 把 src 的 4 个数复制到 dst
        LDI  R1, #src
        LDI  R2, #dst
        LOAD R3, [len]
loop:   LDR  R0, [R1]
        STR  R0, [R2]
        ADDI R1, #1
        ADDI R2, #1
        ADDI R3, #-1
        JNZ  loop
        HALT
len:    .word 4
src:    .word 10, 20, 30, 40
dst:    .word 0, 0, 0, 0
`);

  d("v5-call", 5, "调用同一个子程序两次", `
; 子程序 double：R0 ← 2 × R0
        LOAD R0, [x]
        CALL double    ; 把返回地址压栈，再跳转
        OUT  R0
        LOAD R0, [y]
        CALL double    ; 从另一个地方调用同一段代码
        OUT  R0
        HALT
double: ADD  R0, R0
        RET            ; 弹出返回地址：回到调用者
x:      .word 7
y:      .word 20
`);

  d("v5-nest", 5, "嵌套调用：a² + b²", `
; f(a, b) = a² + b²，f 内部两次调用 sq
; 约定：参数和结果放 R0，子程序可以随意使用 R2、R3
        LOAD R0, [a]
        LOAD R1, [b]
        CALL f
        OUT  R0
        HALT
f:      PUSH R1        ; 保存 b
        CALL sq        ; R0 ← a²
        POP  R1        ; 取回 b
        PUSH R0        ; 保存 a²
        MOV  R0, R1
        CALL sq        ; R0 ← b²
        POP  R1        ; R1 ← a²
        ADD  R0, R1
        RET
sq:     MOV  R2, R0    ; R0 ← R0 × R0（重复加法）
        MOV  R3, R0
        LDI  R0, #0
        ADDI R3, #0    ; 只为设置 Z
        JZ   sq_end
sq_lp:  ADD  R0, R2
        ADDI R3, #-1
        JNZ  sq_lp
sq_end: RET
a:      .word 3
b:      .word 4
`);

  d("v5-rec", 5, "递归：sum(n) = n + sum(n − 1)", `
; 递归求 1 + … + n：每一层都把自己的 n 存在栈上
        LOAD R0, [n]
        CALL sum
        OUT  R0
        HALT
sum:    ADDI R0, #0    ; 只为设置 Z
        JZ   base      ; sum(0) = 0
        PUSH R0        ; 保存这一层的 n
        ADDI R0, #-1
        CALL sum       ; R0 ← sum(n − 1)
        POP  R1        ; 取回这一层的 n
        ADD  R0, R1
base:   RET
n:      .word 4
`);

  d("v6-draw", 6, "在屏幕上画图", `
; 把 8 行图案复制到屏幕（地址 56–63）
        LDI  R1, #pic
        LDI  R2, #56   ; 屏幕第一行的地址
        LDI  R3, #8
loop:   LDR  R0, [R1]
        STR  R0, [R2]  ; 写屏幕和写内存是同一条指令
        ADDI R1, #1
        ADDI R2, #1
        ADDI R3, #-1
        JNZ  loop
        HALT
pic:    .word 0b00111100, 0b01000010, 0b10100101, 0b10000001
        .word 0b10100101, 0b10011001, 0b01000010, 0b00111100
`);

  d("v6-sum", 6, "读 3 个按键并求和（轮询）", `
; 读入 3 个数字键，输出它们的和
        LDI  R0, #0
        LDI  R2, #3    ; 还要读几个
next:   LOAD R1, [48]  ; 地址 48 是键盘
        JZ   next      ; 缓冲空时读到 0：再问一次
        ADD  R0, R1
        ADDI R2, #-1
        JNZ  next
        OUT  R0
        HALT
`);

  d("v6-bar", 6, "按键画条形图", `
; 每按一个数字 k，就在屏幕下一行点亮 k 个像素
        LDI  R2, #56   ; 当前要画的屏幕行
key:    LOAD R1, [48]
        JZ   key       ; 轮询：没有按键就一直问
        LDI  R0, #0
bits:   ADD  R0, R0    ; R0 = R0 × 2 + 1：末尾多一个 1
        ADDI R0, #1
        ADDI R1, #-1
        JNZ  bits
        STR  R0, [R2]
        ADDI R2, #1
        JMP  key
`);
})();
