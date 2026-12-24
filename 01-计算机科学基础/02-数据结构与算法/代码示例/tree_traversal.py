class Node:
    def __init__(self, value, left=None, right=None):
        self.value, self.left, self.right = value, left, right
def inorder(root):
    if root is None:
        return []
    return inorder(root.left) + [root.value] + inorder(root.right)
root = Node(4, Node(2, Node(1), Node(3)), Node(6))
assert inorder(root) == [1, 2, 3, 4, 6]
print(inorder(root))
