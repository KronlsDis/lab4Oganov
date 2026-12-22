from mpi4py import MPI
import numpy as np
from sequential import parse_args, read_data, max_time, check_result, print_result


def auxiliary_arrays_determination(M, numprocs):
    rcounts = np.zeros(numprocs, dtype=np.int32)
    displs = np.zeros(numprocs, dtype=np.int32)
    if numprocs == 1:
        rcounts[0] = M
        return rcounts, displs

    ave, res = divmod(M, numprocs - 1)
    for k in range(1, numprocs):
        if k <= res:
            rcounts[k] = ave + 1
        else:
            rcounts[k] = ave
        displs[k] = displs[k - 1] + rcounts[k - 1]
    return rcounts, displs


def distribute_matrix(comm, A, N, rcounts, displs):
    rank = comm.Get_rank()
    numprocs = comm.Get_size()
    if numprocs == 1:
        return A

    A_part = np.empty((int(rcounts[rank]), N), dtype=np.float64)
    #Ограничиваем временный буфер около 64 МБ
    #Это также предотвращает переполнение смещений Scatterv на больших A
    rows_per_block = max(1, 8000000 // (N * numprocs))
    for offset in range(0, int(rcounts.max()), rows_per_block):
        counts = np.zeros(numprocs, dtype=np.int32)
        shifts = np.zeros(numprocs, dtype=np.int32)
        for k in range(numprocs):
            counts[k] = min(rows_per_block, max(0, int(rcounts[k]) - offset))
            if k > 0:
                shifts[k] = shifts[k - 1] + counts[k - 1]

        send = None
        if rank == 0:
            A_temp = np.empty((int(sum(counts)), N), dtype=np.float64)
            for k in range(numprocs):
                length = int(counts[k])
                if length > 0:
                    begin = int(displs[k]) + offset
                    shift = int(shifts[k])
                    A_temp[shift:shift + length] = A[begin:begin + length]
            send = [A_temp, counts * N, shifts * N, MPI.DOUBLE]

        recv = A_part[offset:offset + int(counts[rank])]
        comm.Scatterv(send, [recv, MPI.DOUBLE], root=0)
    return A_part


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
        A_part = distribute_matrix(comm, A, N, rcounts, displs)
        comm.Bcast([x, MPI.DOUBLE], root=0)
        b_part = np.dot(A_part, x)
        result = np.empty(M, dtype=np.float64) if rank == 0 else None
        recv = [result, rcounts, displs, MPI.DOUBLE] if rank == 0 else None
        comm.Gatherv([b_part, MPI.DOUBLE], recv, root=0)
        times.append(max_time(comm, start))
        errors.append(check_result(comm, result, b))
        del A_part, b_part, result
    print_result(comm, "scatterv", M, N, times, errors)


if __name__ == "__main__":
    main()
