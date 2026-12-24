def subsets(values):
    answers = []
    path = []
    def visit(index):
        if index == len(values):
            answers.append(path.copy())
            return
        visit(index + 1)
        path.append(values[index])
        visit(index + 1)
        path.pop()
    visit(0)
    return answers

result = subsets([1, 2])
assert result == [[], [2], [1], [1, 2]]
assert subsets([]) == [[]]
print(result)
