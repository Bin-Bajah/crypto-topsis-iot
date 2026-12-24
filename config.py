"""Settings for Test 2: seeds, weights and paths."""
from pathlib import Path
BASE = Path.home() / "Desktop" / "crypto_project"
DATA = BASE / "authors_release" / "esm3_output"
OUT = BASE / "test2"
SCHEMES = {"light": 0.2, "balanced": 0.5, "heavy": 0.8}
SIZES = ["0.0078125", "2", "3", "900", "1024", "5120"]
# priority score of (duration, RAM, ROM, battery)
ORDERS = {"Duration_RAM_ROM_Battery": (4, 3, 2, 1), "RAM_ROM_Battery_Duration": (1, 4, 3, 2),
          "ROM_Battery_Duration_RAM": (2, 1, 4, 3), "Battery_Duration_RAM_ROM": (3, 2, 1, 4)}
PRIO = ["Duration Priority", "RAM Usage Priority", "ROM Usage Priority", "Battery Usage Priority"]
HARDWARE = ["IoT CPU Frequency (MHz)", "IoT CPU Core", "IoT RAM (MB)", "IoT ROM (MB)",
            "IoT Battery Capacity (mAh)", "Active Current Draw (mA)"]
N_HARDWARE = 15552
EXPECTED_NG = {"Infeasible": 160920, "Speck128": 124416, "AES-GCM": 46656, "Simon128": 18144,
               "ChaCha20-Poly1305": 7776, "ECC+AES-GCM": 5184, "Ascon128": 5184, "Ascon128a": 4968}
