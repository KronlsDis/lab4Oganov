import numpy as np
from mpi4py import MPI
from sequential import parse_args, read_data, max_time, check_result, print_result
from parallel_scatterv import auxiliary_arrays_determination, distribute_matrix


def distribute_data(comm, A, b, M, N):
    rank, numprocs = comm.Get_rank(), comm.Get_size()
    rcounts_M, displs_M = auxiliary_arrays_determination(M, numprocs)
    A_part = distribute_matrix(comm, A, N, rcounts_M, displs_M)
    b_part = np.empty(int(rcounts_M[rank]), dtype=np.float64)
    send = [b, rcounts_M, displs_M, MPI.DOUBLE] if rank == 0 else None
    comm.Scatterv(send, [b_part, MPI.DOUBLE], root=0)
    return A_part, b_part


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

    comm.Allgatherv([x_part, MPI.DOUBLE], [x, rcounts_N, displs_N, MPI.DOUBLE])
    r_temp = np.dot(A_part.T, np.dot(A_part, x) - b_part)
    comm.Reduce_scatter([r_temp, MPI.DOUBLE], [r_part, MPI.DOUBLE],
                        recvcounts=rcounts_N, op=MPI.SUM)

    for s in range(1, N + 1):
        local_dot[0] = np.dot(r_part, r_part)
        comm.Allreduce([local_dot, MPI.DOUBLE], [global_dot, MPI.DOUBLE], op=MPI.SUM)
        r_squared = global_dot[0]
        if s == 1:
            min_r_squared = r_squared * np.finfo(np.float64).eps ** 2
        if r_squared <= min_r_squared or not np.isfinite(r_squared):
            break

        p_part += r_part / r_squared
        comm.Allgatherv([p_part, MPI.DOUBLE], [p, rcounts_N, displs_N, MPI.DOUBLE])
        q_temp = np.dot(A_part.T, np.dot(A_part, p))
        comm.Reduce_scatter([q_temp, MPI.DOUBLE], [q_part, MPI.DOUBLE],
                            recvcounts=rcounts_N, op=MPI.SUM)

        local_dot[0] = np.dot(p_part, q_part)
        comm.Allreduce([local_dot, MPI.DOUBLE], [global_dot, MPI.DOUBLE], op=MPI.SUM)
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
    rank, numprocs = comm.Get_rank(), comm.Get_size()
    A, b, known, M, N = read_data(comm, args.data)
    rcounts_N, displs_N = auxiliary_arrays_determination(N, numprocs)
    times, errors, steps = [], [], []
    for _ in range(args.repeats):
        comm.Barrier()
        start = MPI.Wtime()
        A_part, b_part = distribute_data(comm, A, b, M, N)
        x_part = np.zeros(int(rcounts_N[rank]), dtype=np.float64)
        iterations, _kernel_time = conjugate_gradient_method(
            comm, A_part, b_part, x_part, N, rcounts_N, displs_N)
        result = np.empty(N, dtype=np.float64) if rank == 0 else None
        recv = [result, rcounts_N, displs_N, MPI.DOUBLE] if rank == 0 else None
        comm.Gatherv([x_part, MPI.DOUBLE], recv, root=0)
        times.append(max_time(comm, start))
        errors.append(check_result(comm, result, known))
        steps.append(iterations)
        del A_part, b_part, x_part, result
    print_result(comm, "cg_full", M, N, times, errors, steps)


if __name__ == "__main__":
    main()
