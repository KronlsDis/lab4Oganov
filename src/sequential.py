from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import json
import numpy as np
from mpi4py import MPI

def parse_args():
    parser = ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats должно быть положительным")
    return args


def read_data(comm, path):
    rank = comm.Get_rank()
    A = b = x = None
    dims = np.empty(2, dtype=np.int32)
    error = None
    if rank == 0:
        try:
            with (path / "in.dat").open() as file:
                N, M = int(file.readline()), int(file.readline())
            A = np.load(path / "A.npy", mmap_mode="r")
            b = np.load(path / "b.npy", mmap_mode="r")
            x = np.load(path / "x.npy")
            if A.shape != (M, N) or b.shape != (M,) or x.shape != (N,):
                raise ValueError("Размеры массивов не совпадают с in.dat")
            if A.dtype != np.float64 or b.dtype != np.float64 or x.dtype != np.float64:
                raise ValueError("Требуются массивы float64")
            dims[:] = M, N
        except (OSError, ValueError) as exc:
            error = str(exc)
    #Строку с сообщением об ошибке передаём как объект Python.
    error = comm.bcast(error, root=0)
    if error is not None:
        raise SystemExit(error)
    comm.Bcast([dims, MPI.INT], root=0)
    M, N = map(int, dims)
    return A, b, x, M, N


def max_time(comm, start):
    elapsed = np.array([MPI.Wtime() - start], dtype=np.float64)
    elapsed_max = np.empty(1, dtype=np.float64)
    comm.Reduce([elapsed, MPI.DOUBLE], [elapsed_max, MPI.DOUBLE],
                op=MPI.MAX, root=0)
    return float(elapsed_max[0]) if comm.Get_rank() == 0 else None


def check_result(comm, result, expected):
    error = np.empty(1, dtype=np.float64)
    if comm.Get_rank() == 0:
        norm = np.linalg.norm(expected)
        error[0] = np.linalg.norm(result - expected)
        if norm > 0:
            error[0] /= norm
    comm.Bcast([error, MPI.DOUBLE], root=0)
    if not np.isfinite(error[0]) or error[0] > 1e-6:
        raise ValueError(f"Ошибка вычислений: {error[0]}")
    return float(error[0])


def print_result(comm, method, M, N, times, errors, steps=None):
    if comm.Get_rank() == 0:
        print(json.dumps([dict(method=method, M=M, N=N,
                               processes=comm.Get_size(),
                               seconds=median(times), error=max(errors),
                               iterations=median(steps) if steps else 0)]))


def sequential_mat_vec_mult(A, x):
    #Для сравнения именно MPI-обменов в трёх версиях используем np.dot
    return np.dot(A, x)


def main():
    args = parse_args()
    comm = MPI.COMM_WORLD
    if comm.Get_size() != 1:
        raise SystemExit("Последовательную программу запускайте на одном процессе")
    A, b, x, M, N = read_data(comm, args.data)
    times, errors = [], []
    for _ in range(args.repeats):
        start = MPI.Wtime()
        result = sequential_mat_vec_mult(A, x)
        times.append(max_time(comm, start))
        errors.append(check_result(comm, result, b))
    print_result(comm, "sequential", M, N, times, errors)


if __name__ == "__main__":
    main()
