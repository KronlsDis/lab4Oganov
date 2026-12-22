import numpy as np
from mpi4py import MPI

if __package__:
    from .parallel_cg_full import distribute_data, parse_args, print_result
else:
    from parallel_cg_full import distribute_data, parse_args, print_result


def conjugate_gradient_method(comm, A_part, b_part, x, N):
    r = np.empty(N, dtype=np.float64)
    p = np.zeros(N, dtype=np.float64)
    q = np.empty(N, dtype=np.float64)
    iterations = 0

    comm.Barrier()
    start_time = MPI.Wtime()

    #Тут считаем начальный вектор r на всех процессах.
    r_temp = np.dot(A_part.T, np.dot(A_part, x) - b_part)
    comm.Allreduce(r_temp, r, op=MPI.SUM)

    for s in range(1, N + 1):
        r_squared = np.dot(r, r)
        if s == 1:
            min_r_squared = r_squared * np.finfo(np.float64).eps ** 2
        if r_squared <= min_r_squared or not np.isfinite(r_squared):
            break

        p += r / r_squared
        q_temp = np.dot(A_part.T, np.dot(A_part, p))
        comm.Allreduce(q_temp, q, op=MPI.SUM)

        step_denominator = np.dot(p, q)
        if step_denominator <= 0 or not np.isfinite(step_denominator):
            break
        x -= p / step_denominator
        iterations += 1
        if s < N:
            r -= q / step_denominator
    return iterations, MPI.Wtime() - start_time


def main():
    args = parse_args()
    comm = MPI.COMM_WORLD
    A, b, A_part, b_part, N = distribute_data(comm, args.data_dir)
    x = np.zeros(N, dtype=np.float64)
    iterations, elapsed_time = conjugate_gradient_method(comm, A_part, b_part, x, N)
    elapsed_time = comm.reduce(elapsed_time, op=MPI.MAX, root=0)
    if comm.Get_rank() == 0:
        print_result(A, b, x, elapsed_time, iterations)


if __name__ == "__main__":
    main()
