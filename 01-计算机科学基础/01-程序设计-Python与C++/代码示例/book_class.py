class Book:
    def __init__(self, title):
        if not title.strip():
            raise ValueError("empty title")
        self.title = title
        self._borrowed = False

    @property
    def borrowed(self):
        return self._borrowed

    def borrow(self):
        if self._borrowed:
            raise ValueError("already borrowed")
        self._borrowed = True

    def give_back(self):
        if not self._borrowed:
            raise ValueError("not borrowed")
        self._borrowed = False

first = Book("Python")
second = Book("C++")
first.borrow()
print(first.title, first.borrowed, second.borrowed)
try:
    first.borrow()
except ValueError as error:
    print(error)
first.give_back()
print(first.borrowed)
