from pathlib import Path
from tempfile import TemporaryDirectory
with TemporaryDirectory() as directory:
    path = Path(directory) / "note.txt"
    with path.open("w", encoding="utf-8") as stream:
        stream.write("hello\n")
    with path.open("r", encoding="utf-8") as stream:
        text = stream.read()
    print(text.strip(), stream.closed)
