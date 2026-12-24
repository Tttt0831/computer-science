from functools import wraps

def collect(value, output=None):
    if output is None:
        output = []
    output.append(value)
    return output

def announce(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        print("calling", function.__name__)
        return function(*args, **kwargs)
    return wrapper

@announce
def greet(name, *, prefix="Hello"):
    return f"{prefix}, {name}"

print(collect(1), collect(2))
print(greet("Lin", prefix="Hi"))
