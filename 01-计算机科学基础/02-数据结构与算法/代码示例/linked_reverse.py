class Node:
    def __init__(self, value, next_node=None):
        self.value = value
        self.next = next_node

def reverse(head):
    previous = None
    current = head
    while current is not None:
        following = current.next
        current.next = previous
        previous = current
        current = following
    return previous

def to_list(head):
    result = []
    while head is not None:
        result.append(head.value)
        head = head.next
    return result

head = Node(1, Node(2, Node(3)))
assert reverse(None) is None
head = reverse(head)
assert to_list(head) == [3, 2, 1]
print(to_list(head))
