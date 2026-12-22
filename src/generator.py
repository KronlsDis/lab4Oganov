from pathlib import Path
import argparse
import numpy as np

SIZES = {"A": (20000000, 200), "B": (8000000, 500), "C": (2000000, 1000)}


def generate(path, M, N):
    path.mkdir(parents=True, exist_ok=True)
    if (path / "x.npy").exists():
        if np.load(path / "A.npy", mmap_mode="r").shape != (M, N):
            raise ValueError(f"Другой размер данных в {path}")
        (path / "in.dat").write_text(f"{N}\n{M}\n", encoding="ascii")
        return
    rng = np.random.default_rng(42)
    x = rng.uniform(-1, 1, N)
    A = np.lib.format.open_memmap(path / "A.npy", mode="w+", dtype="float64", shape=(M, N))
    b = np.lib.format.open_memmap(path / "b.npy", mode="w+", dtype="float64", shape=(M,))
    for j in range(0, M, 4096):
        block = A[j:j+4096]
        block[:] = rng.uniform(-1, 1, block.shape)
        b[j:j+len(block)] = np.dot(block, x)
    A.flush()
    b.flush()
    np.save(path / "x.npy", x)
    (path / "in.dat").write_text(f"{N}\n{M}\n", encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    for name, (M, N) in SIZES.items():
        if args.local:
            M //= 1000
        generate(args.data_dir / name, M, N)
