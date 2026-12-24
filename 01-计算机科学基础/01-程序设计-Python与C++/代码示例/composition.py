class ConsoleSender:
    def send(self, message):
        print("notice:", message)

class MemorySender:
    def __init__(self):
        self.messages = []
    def send(self, message):
        self.messages.append(message)

class Reminder:
    def __init__(self, sender):
        self._sender = sender
    def remind(self, title):
        self._sender.send(f"Return {title}")

Reminder(ConsoleSender()).remind("Python")
memory = MemorySender()
Reminder(memory).remind("C++")
print(memory.messages)
