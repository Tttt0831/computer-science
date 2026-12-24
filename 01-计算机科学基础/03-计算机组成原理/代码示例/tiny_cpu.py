memory = [3, 4, 0]
registers = {'R0': 0, 'R1': 0}
program = [('LOAD', 'R0', 0), ('LOAD', 'R1', 1),
           ('ADD', 'R0', 'R1'), ('STORE', 2, 'R0'), ('HALT',)]
pc = 0
while True:
    instruction = program[pc]
    opcode = instruction[0]
    if opcode == 'HALT':
        break
    if opcode == 'LOAD':
        registers[instruction[1]] = memory[instruction[2]]
    elif opcode == 'ADD':
        registers[instruction[1]] += registers[instruction[2]]
    elif opcode == 'STORE':
        memory[instruction[1]] = registers[instruction[2]]
    else:
        raise ValueError('unknown instruction')
    pc += 1
assert memory == [3, 4, 7]
assert pc == 4
print(memory, registers['R0'], pc)
