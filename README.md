# Лабораторная работа №4

В `src` находятся копии вычислительных программ предыдущих лабораторных. Таймеры во всех копиях используют `MPI.Wtime()`. Алгоритмы и границы замеров взяты из исходных программ.

| Лабораторная | Скрипты в `src` | Входные данные по умолчанию |
|---|---|---|
| №1 | `sequential.py`, `parallel_send_recv.py`, `parallel_scatterv.py` | `../lab1-oganov/lab1Oganov/data` |
| №2 | `parallel_dot_product.py`, `parallel_matvec.py` | Встроенный вектор для скалярного произведения и `../lab2Oganov/data` для матрицы |
| №3 | `parallel_cg_full.py`, `parallel_cg_simple.py` | `../lab3Oganov/data` |

Команды из корня `lab4Oganov` в Git Bash.

```bash
python -m pip install -r requirements.txt
export PYTHONUTF8=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1

python src/sequential.py
mpiexec -n 2 python src/parallel_send_recv.py
mpiexec -n 2 python src/parallel_scatterv.py
mpiexec -n 2 python src/parallel_dot_product.py
mpiexec -n 2 python src/parallel_matvec.py
mpiexec -n 2 python src/parallel_cg_full.py
mpiexec -n 2 python src/parallel_cg_simple.py
```

ЛР1 записывает в текущую папку `Results_sequential.dat` и `Results_parallel.dat`. Обе параллельные версии используют один и тот же файл результата. Чтобы читать свой набор данных в скриптах ЛР1 или в `parallel_matvec.py`, задай `LAB4_DATA_DIR`. Для скриптов ЛР3 укажи `--data-dir`. В ЛР1 входной вектор имеет длину $N$, в `parallel_matvec.py` длину $M$. В ЛР3 используется `bData.dat` длины $M$.

Для сравнения времени меняй число процессов в `mpiexec -n` и используй один набор данных для всех запусков одной программы. Замеры в `results/local` получены на предыдущей реализации.

Для полноразмерных наборов A и B из задания по-прежнему потребуется изменить передачу матрицы блоками, поскольку смещения `Scatterv` в этих копиях имеют тип `int32`.
Для полноразмерных тестов программа подготовлена к запуску с исходными размерами, включая генерацию данных и вывод таблиц. Показатели локальной серии отдельно хранятся в results/lab4.
Новая серия ЛР4 выполняется через experiment.py и benchmark.py. Время измеряется только фактическими запусками; исходный размер A, B и C поддерживается генератором с двоичными файлами.

```bash
python src/generator.py data_local --local
python src/benchmark.py data_local results/lab4
```

Для полноразмерной серии на кластере:
```bash
python src/generator.py data_full
python src/benchmark.py data_full results/full
```

Для запуска одного набора можно задать `--datasets C`. Вычислительные скрипты из ЛР1–ЛР3 в src можно также запускать отдельно, как показано выше.
