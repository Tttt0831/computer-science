class Book:
    def __init__(self, title):
        if not title.strip():
            raise ValueError("empty title")
        self._title = title
        self._borrowed = False

    @property
    def title(self):
        return self._title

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

class Library:
    def __init__(self):
        self._books = {}

    def add(self, book_id, title):
        if not book_id.strip() or book_id in self._books:
            raise ValueError("invalid or duplicate id")
        self._books[book_id] = Book(title)

    def _find(self, book_id):
        if book_id not in self._books:
            raise ValueError("unknown id")
        return self._books[book_id]

    def borrow(self, book_id):
        book = self._find(book_id)
        book.borrow()
        return book.title

    def give_back(self, book_id):
        book = self._find(book_id)
        book.give_back()
        return book.title

    def is_borrowed(self, book_id):
        return self._find(book_id).borrowed

class MemorySender:
    def __init__(self):
        self.messages = []

    def send(self, message):
        self.messages.append(message)

class LoanService:
    def __init__(self, library, sender):
        self._library = library
        self._sender = sender

    def borrow(self, book_id):
        title = self._library.borrow(book_id)
        self._sender.send(f"borrowed: {title}")

    def give_back(self, book_id):
        title = self._library.give_back(book_id)
        self._sender.send(f"returned: {title}")

def must_reject(operation):
    try:
        operation()
    except ValueError:
        return
    raise AssertionError("operation should have failed")

library = Library()
library.add("B1", "Python")
library.add("B2", "C++")
sender = MemorySender()
service = LoanService(library, sender)
service.borrow("B1")
assert library.is_borrowed("B1")
assert not library.is_borrowed("B2")
must_reject(lambda: service.borrow("B1"))
must_reject(lambda: service.borrow("missing"))
must_reject(lambda: library.add("B1", "Other"))
assert library.is_borrowed("B1")
assert sender.messages == ["borrowed: Python"]
service.give_back("B1")
must_reject(lambda: service.give_back("B1"))
assert not library.is_borrowed("B1")
assert sender.messages == ["borrowed: Python", "returned: Python"]
print("project checks passed")
print(*sender.messages, sep="\n")
