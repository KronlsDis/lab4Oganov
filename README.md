# Лабораторная работа №4

В `src` находятся программы из ЛР1–3 с общими входными данными и замером времени через `MPI.Wtime()`. В каждой команде указывается каталог набора данных.

Команды выполняются из папки `lab4Oganov` в Git Bash.

```bash
python -m pip install -r requirements.txt
python src/generator.py data_local --local
python src/benchmark.py data_local results/current --processes 1 2 4 8 16 32 64 --repeats 3
```

Отдельные программы можно запускать следующим образом:

```bash
mpiexec -n 1 python src/sequential.py data_local/A
mpiexec -n 4 python src/parallel_send_recv.py data_local/A
mpiexec -n 4 python src/parallel_scatterv.py data_local/A
mpiexec -n 4 python src/parallel_dot_product.py data_local/A
mpiexec -n 4 python src/parallel_matvec.py data_local/A
mpiexec -n 4 python src/parallel_cg_full.py data_local/A
mpiexec -n 4 python src/parallel_cg_simple.py data_local/A
```

Для запуска эксперимента на исходных размерах на оборудовании с достаточным объёмом памяти подготовлены команды:

```bash
python src/generator.py data_full
python src/benchmark.py data_full results/full --processes 1 2 4 8 16 32 64 --repeats 3
```

Таблицы и графики для локальных наборов находятся в [отчёте](report.md).
