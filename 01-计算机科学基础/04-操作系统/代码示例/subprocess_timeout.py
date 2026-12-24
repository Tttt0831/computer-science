import subprocess
import sys
try:
    subprocess.run([sys.executable, '-c', 'import time; time.sleep(5)'],
                   timeout=0.2, check=True, capture_output=True)
except subprocess.TimeoutExpired:
    print('timeout handled')
else:
    raise AssertionError('expected timeout')
