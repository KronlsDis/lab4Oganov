import argparse
import json
from pathlib import Path
from statistics import median
import numpy as np
from mpi4py import MPI
from parallel_cg_full import auxiliary_arrays_determination, conjugate_gradient_method as cg_full
from parallel_cg_simple import conjugate_gradient_method as cg_simple


def matvec(comm, A, x, rcounts, displs, scatter):
    rank = comm.Get_rank()
    size = comm.Get_size()
    N = A.shape[1]
    if size == 1:
        return np.dot(A, x)
    b_part = np.empty(rcounts[rank])
    # Раздаём строки порциями, чтобы смещения Scatterv помещались в int32.
    block_size = max(1, 8000000 // (N * size))
    for offset in range(0, int(rcounts.max()), block_size):
        counts = np.clip(rcounts - offset, 0, block_size)
        A_part = np.empty((counts[rank], N))
        if rank == 0:
            parts = [A[int(j)+offset:int(j)+offset+int(n)] for j, n in zip(displs, counts)]
        if scatter:
            send = None
            if rank == 0:
                shifts = np.zeros_like(counts)
                shifts[1:] = np.cumsum(counts[:-1])
                send = [np.concatenate(parts), counts*N, shifts*N, MPI.DOUBLE]
            comm.Scatterv(send, A_part, root=0)
        elif rank == 0:
            for k in range(1, size):
                comm.Send(parts[k], dest=k)
        else:
            comm.Recv(A_part, source=0)
        b_part[offset:offset+counts[rank]] = np.dot(A_part, x)
    b = np.empty(A.shape[0]) if rank == 0 else None
    if scatter:
        comm.Gatherv(b_part, [b, rcounts, displs, MPI.DOUBLE] if rank == 0 else None, root=0)
    elif rank == 0:
        for k in range(1, size):
            comm.Recv(b[displs[k]:displs[k]+rcounts[k]], source=k)
    else:
        comm.Send(b_part, dest=0)
    return b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cg-only", action="store_true")
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    A = np.load(args.data / "A.npy", mmap_mode="r")
    b = np.load(args.data / "b.npy", mmap_mode="r")
    M, N = A.shape
    known = np.load(args.data / "x.npy")
    counts, displs = auxiliary_arrays_determination(M, size)
    counts_N, displs_N = auxiliary_arrays_determination(N, size)
    start = int(displs[rank])
    A_part = A[start:start+counts[rank]]
    b_part = b[start:start+counts[rank]]
    A_part.sum()
    b_part.sum()
    expected_dot = np.dot(b, b) if rank == 0 else None
    expected_transpose = np.dot(A.T, b) if rank == 0 else None
    if rank == 0:
        A.sum()
    rows = []
    methods = ("cg_full", "cg_simple") if args.cg_only else ("send_recv", "scatterv", "dot", "transpose", "cg_full", "cg_simple")
    for method in methods:
        times = []
        errors = []
        steps = []
        for _ in range(args.repeats):
            x = known.copy()
            comm.Barrier()
            start_time = MPI.Wtime()
            if method in ("send_recv", "scatterv"):
                comm.Bcast(x, root=0)
                result = matvec(comm, A, x, counts, displs, method == "scatterv")
            elif method in ("dot", "transpose"):
                part = np.array([np.dot(b_part, b_part)]) if method == "dot" else np.dot(A_part.T, b_part)
                result = np.empty_like(part) if rank == 0 else None
                comm.Reduce(part, result, op=MPI.SUM, root=0)
            elif method == "cg_full":
                x_part = np.zeros(counts_N[rank])
                iterations, _ = cg_full(comm, A_part, b_part, x_part, N, counts_N, displs_N)
                result = np.empty(N) if rank == 0 else None
                comm.Gatherv(x_part, [result, counts_N, displs_N, MPI.DOUBLE] if rank == 0 else None, root=0)
            else:
                result = np.zeros(N)
                iterations, _ = cg_simple(comm, A_part, b_part, result, N)
            elapsed = comm.reduce(MPI.Wtime()-start_time, op=MPI.MAX, root=0)
            if rank == 0:
                if method in ("send_recv", "scatterv"):
                    expected = b
                elif method == "dot":
                    expected = expected_dot
                elif method == "transpose":
                    expected = expected_transpose
                else:
                    expected = known
                error = float(np.linalg.norm(result-expected) / max(np.linalg.norm(expected), 1e-30))
                times.append(elapsed)
                errors.append(error)
                if method.startswith("cg"):
                    steps.append(iterations)
            else:
                error = None
            error = comm.bcast(error, root=0)
            if not np.isfinite(error) or error > 1e-6:
                raise ValueError(f"{method}: ошибка {error}")
        if rank == 0:
            rows.append(dict(method=method, M=M, N=N, processes=size, seconds=median(times),
                             error=max(errors), iterations=median(steps) if steps else 0))
    if rank == 0:
        print(json.dumps(rows))


if __name__ == "__main__":
    main()
