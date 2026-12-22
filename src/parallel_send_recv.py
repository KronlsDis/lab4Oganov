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
    if rank != 0:
        x = np.empty(N, dtype=np.float64)

    times, errors = [], []
    for _ in range(args.repeats):
        comm.Barrier()
        start = MPI.Wtime()

        #Большие блоки пересылаем порциями.
        rows_per_block = max(1, 8000000 // (N * numprocs))
        if numprocs == 1:
            A_part = A
        else:
            A_part = np.empty((int(rcounts[rank]), N), dtype=np.float64)
            if rank == 0:
                for k in range(1, numprocs):
                    first = int(displs[k])
                    for j in range(0, int(rcounts[k]), rows_per_block):
                        length = min(rows_per_block, int(rcounts[k]) - j)
                        comm.Send([A[first+j:first+j+length], MPI.DOUBLE],
                                  dest=k, tag=0)
            else:
                for j in range(0, int(rcounts[rank]), rows_per_block):
                    length = min(rows_per_block, int(rcounts[rank]) - j)
                    comm.Recv([A_part[j:j+length], MPI.DOUBLE], source=0, tag=0)

        comm.Bcast([x, MPI.DOUBLE], root=0)
        b_part = np.dot(A_part, x)

        if rank == 0:
            result = np.empty(M, dtype=np.float64)
            if numprocs == 1:
                result[:] = b_part
            else:
                status = MPI.Status()
                for k in range(1, numprocs):
                    comm.Probe(source=MPI.ANY_SOURCE, tag=1, status=status)
                    source = status.Get_source()
                    first = int(displs[source])
                    length = int(rcounts[source])
                    comm.Recv([result[first:first+length], MPI.DOUBLE],
                              source=source, tag=1)
        else:
            comm.Send([b_part, MPI.DOUBLE], dest=0, tag=1)
            result = None

        times.append(max_time(comm, start))
        errors.append(check_result(comm, result, b))
        del A_part, b_part, result
    print_result(comm, "send_recv", M, N, times, errors)


if __name__ == "__main__":
    main()
