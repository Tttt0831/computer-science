from abc import ABC, abstractmethod

class Sender(ABC):
    def __init__(self, prefix):
        self._prefix = prefix

    @abstractmethod
    def send(self, message):
        pass

class ConsoleSender(Sender):
    def __init__(self, prefix="notice"):
        super().__init__(prefix)

    @classmethod
    def for_debug(cls):
        return cls(prefix="debug")

    @staticmethod
    def valid_message(message):
        return bool(message.strip())

    def send(self, message):
        if not self.valid_message(message):
            raise ValueError("empty message")
        print(f"{self._prefix}: {message}")

sender = ConsoleSender.for_debug()
sender.send("Return Python")
print(ConsoleSender.valid_message("  "))
