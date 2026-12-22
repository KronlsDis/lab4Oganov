from mpi4py import MPI
import numpy as np
from sequential import parse_args, read_data, max_time, check_result, print_result
from parallel_scatterv import auxiliary_arrays_determination


def main():
    args = parse_args()
    comm = MPI.COMM_WORLD
    rank, numprocs = comm.Get_rank(), comm.Get_size()
    A, b, x, M, N = read_data(comm, args.data)
    rcounts, displs = auxiliary_arrays_determination(M, numprocs)
    #Скалярное произведение: в качестве вектора берём b длины M.
    expected = np.array([np.dot(b, b)]) if rank == 0 else None
    times, errors = [], []
    for _ in range(args.repeats):
        comm.Barrier()
        start = MPI.Wtime()
        b_part = np.empty(int(rcounts[rank]), dtype=np.float64)
        send = [b, rcounts, displs, MPI.DOUBLE] if rank == 0 else None
        comm.Scatterv(send, [b_part, MPI.DOUBLE], root=0)
        ScalP_temp = np.array([np.dot(b_part, b_part)], dtype=np.float64)
        ScalP = np.empty(1, dtype=np.float64)
        comm.Reduce([ScalP_temp, MPI.DOUBLE], [ScalP, MPI.DOUBLE],
                    op=MPI.SUM, root=0)
        times.append(max_time(comm, start))
        errors.append(check_result(comm, ScalP, expected))
    print_result(comm, "dot", M, N, times, errors)


if __name__ == "__main__":
    main()
