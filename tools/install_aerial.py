"""Install the optional YOLO11n OBB checkpoint from the official release."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recognition.core.aerial import SHA256, WEIGHTS


def install():
    if WEIGHTS.exists():
        if sha256(WEIGHTS.read_bytes()).hexdigest() != SHA256:
            raise ValueError(f'Unexpected local checkpoint. Inspect {WEIGHTS} before replacing it.')
        return
    url = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-obb.pt'
    with urlopen(url, timeout=60) as response:
        data = response.read(10 * 1024 * 1024)
    if sha256(data).hexdigest() != SHA256:
        raise ValueError('Aerial checkpoint checksum mismatch')
    with WEIGHTS.open('xb') as file:
        file.write(data)


if __name__ == '__main__':
    install()
    print(f'Validated {WEIGHTS}')
