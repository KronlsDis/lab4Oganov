from mpi4py import MPI
import numpy as np
from sequential import parse_args, read_data, max_time, check_result, print_result
from parallel_scatterv import auxiliary_arrays_determination, distribute_matrix


def main():
    args = parse_args()
    comm = MPI.COMM_WORLD
    rank, numprocs = comm.Get_rank(), comm.Get_size()
    A, b, x, M, N = read_data(comm, args.data)
    rcounts, displs = auxiliary_arrays_determination(M, numprocs)
    #Транспонированная матрица: A.T @ b, вектор b имеет длину M.
    expected = np.dot(A.T, b) if rank == 0 else None
    times, errors = [], []
    for _ in range(args.repeats):
        comm.Barrier()
        start = MPI.Wtime()
        A_part = distribute_matrix(comm, A, N, rcounts, displs)
        b_part = np.empty(int(rcounts[rank]), dtype=np.float64)
        send = [b, rcounts, displs, MPI.DOUBLE] if rank == 0 else None
        comm.Scatterv(send, [b_part, MPI.DOUBLE], root=0)

        result_temp = np.dot(A_part.T, b_part)
        result = np.empty(N, dtype=np.float64)
        comm.Reduce([result_temp, MPI.DOUBLE], [result, MPI.DOUBLE],
                    op=MPI.SUM, root=0)

        times.append(max_time(comm, start))
        errors.append(check_result(comm, result, expected))
        del A_part, b_part
    print_result(comm, "transpose", M, N, times, errors)


if __name__ == "__main__":
    main()
