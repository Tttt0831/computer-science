import json
import subprocess
import sys
child = "import json,sys; values=json.load(sys.stdin); print(sum(values))"
result = subprocess.run([sys.executable, '-c', child],
                        input=json.dumps([2, 3, 5]), text=True,
                        capture_output=True, check=True, timeout=5)
assert result.stdout.strip() == '10'
print('child sum:', result.stdout.strip())
