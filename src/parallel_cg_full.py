from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from mpi4py import MPI


def auxiliary_arrays_determination(length, numprocs):
    rcounts = np.zeros(numprocs, dtype=np.int32)
    displs = np.zeros(numprocs, dtype=np.int32)
    if numprocs == 1:
        rcounts[0] = length
        return rcounts, displs

    ave, res = divmod(length, numprocs - 1)
    for k in range(1, numprocs):
        rcounts[k] = ave
        if k <= res:
            rcounts[k] += 1
        displs[k] = displs[k - 1] + rcounts[k - 1]
    return rcounts, displs


def read_data(data_dir):
    with (data_dir / "in.dat").open() as dimensions:
        N = int(dimensions.readline())
        M = int(dimensions.readline())
    if not 0 < N <= M:
        raise ValueError("Требуется матрица с размерами M >= N > 0.")
    A = np.loadtxt(data_dir / "AData.dat").reshape(M, N)
    b = np.loadtxt(data_dir / "bData.dat").reshape(M)
    if not (np.isfinite(A).all() and np.isfinite(b).all()):
        raise ValueError("Входные данные должны быть конечными числами.")
    return A, b


def distribute_data(comm, data_dir):
    rank = comm.Get_rank()
    numprocs = comm.Get_size()
    A = b = None
    N = np.zeros(1, dtype=np.int32)
    error = None
    if rank == 0:
        try:
            A, b = read_data(data_dir)
            N[0] = A.shape[1]
        except (OSError, ValueError) as exc:
            error = str(exc)

    error = comm.bcast(error, root=0)
    if error is not None:
        raise SystemExit(f"Ошибка чтения данных: {error}" if rank == 0 else 1)
    comm.Bcast([N, MPI.INT], root=0)
    N = int(N[0])

    M_part = np.zeros(1, dtype=np.int32)
    rcounts_M = send_A = send_b = None
    if rank == 0:
        rcounts_M, displs_M = auxiliary_arrays_determination(A.shape[0], numprocs)
        send_A = [A, rcounts_M * N, displs_M * N, MPI.DOUBLE]
        send_b = [b, rcounts_M, displs_M, MPI.DOUBLE]
    comm.Scatter(rcounts_M, M_part, root=0)

    rows = int(M_part[0])
    A_part = np.empty((rows, N), dtype=np.float64)
    b_part = np.empty(rows, dtype=np.float64)
    comm.Scatterv(send_A, A_part, root=0)
    comm.Scatterv(send_b, b_part, root=0)
    return A, b, A_part, b_part, N


def parse_args():
    data_dir = Path(__file__).resolve().parents[2] / "lab3Oganov/data"
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=data_dir)
    return parser.parse_args()


def print_result(A, b, x, elapsed_time, iterations):
    expected = np.linalg.lstsq(A, b, rcond=None)[0]
    print("Параллельный результат: [" + " ".join(format(v, ".17g") for v in x) + "]")
    print(f"Норма разности ||Ax - b||: {np.linalg.norm(A @ x - b):.9e}")
    print(f"Разность с NumPy ||x - x_numpy||: {np.linalg.norm(x - expected):.9e}")
    if np.allclose(x, expected, rtol=1e-6, atol=1e-8):
        print("Проверка пройдена: результаты совпадают.")
    else:
        print("Результат отличается от решения NumPy.")
    print(f"Количество итераций: {iterations}")
    print(f"Время вычислительного ядра: {elapsed_time:.9f} секунд")


def conjugate_gradient_method(comm, A_part, b_part, x_part, N,
                              rcounts_N, displs_N):
    x = np.empty(N, dtype=np.float64)
    p = np.empty(N, dtype=np.float64)
    p_part = np.zeros_like(x_part)
    r_part = np.empty_like(x_part)
    q_part = np.empty_like(x_part)
    local_dot = np.empty(1, dtype=np.float64)
    global_dot = np.empty_like(local_dot)
    iterations = 0

    comm.Barrier()
    start_time = MPI.Wtime()

    # Здесь собираем x и считаем начальный вектор r.
    comm.Allgatherv(x_part, [x, rcounts_N, displs_N, MPI.DOUBLE])
    r_temp = np.dot(A_part.T, np.dot(A_part, x) - b_part)
    comm.Reduce_scatter(r_temp, r_part, recvcounts=rcounts_N, op=MPI.SUM)

    for s in range(1, N + 1):
        local_dot[0] = np.dot(r_part, r_part)
        comm.Allreduce(local_dot, global_dot, op=MPI.SUM)
        r_squared = global_dot[0]
        if s == 1:
            min_r_squared = r_squared * np.finfo(np.float64).eps ** 2
        if r_squared <= min_r_squared or not np.isfinite(r_squared):
            break

        p_part += r_part / r_squared
        comm.Allgatherv(p_part, [p, rcounts_N, displs_N, MPI.DOUBLE])
        q_temp = np.dot(A_part.T, np.dot(A_part, p))
        comm.Reduce_scatter(q_temp, q_part, recvcounts=rcounts_N, op=MPI.SUM)

        local_dot[0] = np.dot(p_part, q_part)
        comm.Allreduce(local_dot, global_dot, op=MPI.SUM)
        step_denominator = global_dot[0]
        if step_denominator <= 0 or not np.isfinite(step_denominator):
            break
        x_part -= p_part / step_denominator
        iterations += 1
        if s < N:
            r_part -= q_part / step_denominator
    return iterations, MPI.Wtime() - start_time


def main():
    args = parse_args()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    A, b, A_part, b_part, N = distribute_data(comm, args.data_dir)
    rcounts_N, displs_N = auxiliary_arrays_determination(N, comm.Get_size())
    x = np.zeros(N, dtype=np.float64) if rank == 0 else None
    x_buffer = [x, rcounts_N, displs_N, MPI.DOUBLE] if rank == 0 else None
    x_part = np.empty(rcounts_N[rank], dtype=np.float64)
    comm.Scatterv(x_buffer, x_part, root=0)

    iterations, elapsed_time = conjugate_gradient_method(
        comm, A_part, b_part, x_part, N, rcounts_N, displs_N
    )
    elapsed_time = comm.reduce(elapsed_time, op=MPI.MAX, root=0)
    comm.Gatherv(x_part, x_buffer, root=0)
    if rank == 0:
        print_result(A, b, x, elapsed_time, iterations)


if __name__ == "__main__":
    main()
