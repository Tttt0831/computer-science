from collections import deque
def balanced(text):
    stack = []
    expected = {')': '(', ']': '[', '}': '{'}
    for char in text:
        if char in '([{':
            stack.append(char)
        elif char in expected:
            if not stack or stack.pop() != expected[char]:
                return False
    return not stack

assert balanced('([])')
assert not balanced('([)]')
assert not balanced('(')
queue = deque(['A', 'B'])
queue.append('C')
print(balanced('([])'), queue.popleft(), list(queue))
