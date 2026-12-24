"""Table A3 (as approved): C1 AEAD, C2 strength, C3 standardisation, C4 post-quantum."""
import numpy as np
import pandas as pd
SYM = {"AES-GCM": (1, .5, 1.0, .5), "Ascon128": (1, .5, .75, .5), "Ascon128a": (1, .5, .75, .5),
       "ChaCha20-Poly1305": (1, 1.0, .75, 1.0), "Present128": (0, .5, .75, .5),
       "Simon128": (0, .5, 0, .5), "Speck128": (0, .5, 0, .5), "Twine128": (0, .5, .25, .5)}
TABLE = dict(SYM)
for name, (c1, c2, c3, c4) in SYM.items():
    TABLE["ECC+" + name] = (c1, .5, .75 if name == "ChaCha20-Poly1305" else c3, 0)
ALGOS = list(TABLE)
SCORE = np.array([sum(TABLE[a]) / 4 for a in ALGOS])
AEAD = {a: bool(TABLE[a][0]) for a in ALGOS}

def table():
    d = pd.DataFrame.from_dict(TABLE, orient="index", columns=["C1", "C2", "C3", "C4"])
    d["Security score"] = SCORE
    d.index.name = "Algorithm"
    return d
