import numpy as np
from mpi4py import MPI
from sequential import parse_args, read_data, max_time, check_result, print_result
from parallel_cg_full import distribute_data


def conjugate_gradient_method(comm, A_part, b_part, x, N):
    r = np.empty(N, dtype=np.float64)
    p = np.zeros(N, dtype=np.float64)
    q = np.empty(N, dtype=np.float64)
    iterations = 0

    comm.Barrier()
    start_time = MPI.Wtime()

    #Начальный вектор r на всех процессах.
    r_temp = np.dot(A_part.T, np.dot(A_part, x) - b_part)
    comm.Allreduce([r_temp, MPI.DOUBLE], [r, MPI.DOUBLE], op=MPI.SUM)

    for s in range(1, N + 1):
        r_squared = np.dot(r, r)
        if s == 1:
            min_r_squared = r_squared * np.finfo(np.float64).eps ** 2
        if r_squared <= min_r_squared or not np.isfinite(r_squared):
            break

        p += r / r_squared
        q_temp = np.dot(A_part.T, np.dot(A_part, p))
        comm.Allreduce([q_temp, MPI.DOUBLE], [q, MPI.DOUBLE], op=MPI.SUM)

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
    A, b, known, M, N = read_data(comm, args.data)
    times, errors, steps = [], [], []
    for _ in range(args.repeats):
        comm.Barrier()
        start = MPI.Wtime()
        A_part, b_part = distribute_data(comm, A, b, M, N)
        x = np.zeros(N, dtype=np.float64)
        iterations, _kernel_time = conjugate_gradient_method(comm, A_part, b_part, x, N)
        times.append(max_time(comm, start))
        errors.append(check_result(comm, x, known))
        steps.append(iterations)
        del A_part, b_part, x
    print_result(comm, "cg_simple", M, N, times, errors, steps)


if __name__ == "__main__":
    main()
