# Programming Task Exercise Sheet 1

You need:
- Linux or macOS, or WSL under Windows (Ubuntu 24.04 or newer)
- an MPI implementation, e.g., Open MPI
  - Ubuntu: `apt install openmpi-bin libopenmpi-dev`
  - macOS: `brew install open-mpi`
  - Windows: use WSL, continue as for Ubuntu
- a C++20 compiler: `g++` >= 13 or a recent `clang++` (Ubuntu 24.04: `apt install g++`)
- `CMake` >= 3.25 [^1] (Ubuntu 22.04 ships an older version; use `pip install cmake` or upgrade to 24.04)
- `git` (CMake downloads the dependencies)
- for the experiments: [`uv`](https://docs.astral.sh/uv/getting-started/installation/) (recommended).
  It installs a suitable Python version and the required packages (`matplotlib`, `seaborn`, `pandas`, see `pyproject.toml`)
  automatically on first use. Alternatively, use your system's Python >= 3.11 with these packages installed.

We recommend installing these tools directly on your machine (or in WSL).
If that does not work for you, see [Optional: Docker](#optional-docker) at the end of this file.

## Task (20P)

In this task, you will implement the 2D matrix multiplication algorithm from the lecture (Slide 69)
and a memory efficient version of it, called Cannon's algorithm, using MPI.

As supplementary material, take a look at Chapter 5.4 from the book "Introduction to Parallel Computing: Design and Analysis of Algorithms" by Kumar, et al.
The chapter is available on [ILIAS](https://ilias.studium.kit.edu/goto.php/file/2823070/download).

The current MPI standard is available [here](https://www.mpi-forum.org/docs/).
MPI only has a C interface, but we also provide the C++ wrapper library KaMPIng-v2, which facilitates MPI programming in C++ [^3].
The lecture's KaMPIng examples use the same library. You can browse the framework code
and the KaMPIng-v2 [documentation](https://kamping-site.github.io/kamping-v2/) to get familiar with it,
but you are also allowed to use raw MPI calls if you prefer.
MPI functions that might be useful for this task include:
- `MPI_Sendrecv_(replace)`
- `MPI_Allgather`
- `MPI_Cart_shift`

Please **only** modify the file `matmult.hpp`. This is the file that you will submit later.
The other files are provided to help you set up the project and run experiments, but you can/should peek around the rest of framework.
Take a look at the comments in `matmult.hpp` and implement the missing parts of the implementation marked with TODO:

- `mat_mult_add`: warm-up, implement the local matrix multiplication and addition **(+2P)**
- `block_mat_mult_add`: implement the block matrix multiplication algorithm (see Program 5.3 in the book chapter)
  and adapt it to work with arbitrary matrix sizes. Note that the matrices are stored block-wise, not in plain row-major order;
  the documentation in `matmult.hpp` describes the layout. **(+3P)**
- `dist_mat_mult_add_simple`: implement the simple distributed 2D matrix multiplication algorithm from the lecture
  (Slide 69, book chapter 5.4.1), which gathers all matrices in the processor row and column **(+5P)**
- `dist_mat_mult_add_cannon`: implement Cannon's algorithm (book chapter 5.4.2) **(+10P)**

The input matrices A and B must **not** be modified by any of your functions; only C is an output.
If you need modified copies (e.g., for Cannon's algorithm), use temporary buffers.

The function `dist_mat_mult_add_gather_on_root` is used as a baseline,
so you should peek at it to understand the requirements on data layouts.

The project automatically downloads and compiles a few dependencies, which you **can** use by just including the headers, but don't have to.
The dependencies are:
- [KaMPIng-v2](https://github.com/kamping-site/kamping-v2): A C++ library for easier MPI programming, developed at our chair.
- [kassert](https://github.com/kamping-site/kassert): A lightweight assertion library for C++.
- [range-v3](https://github.com/ericniebler/range-v3): A library that adds range support to C++, even before C++20.
- [fmtlib](https://github.com/fmtlib/fmt): A modern formatting library for C++. Helpful for logging and debugging.


## Building and testing

1. Compile your code using
```console
cmake --preset release
cmake --build --preset release
```

2. Run the tests. They check each subtask with 1, 4 and 9 MPI processes, including that A and B are not modified.
On failure, the output lists the failing tests; the test names correspond to the subtasks
(`MatMultAdd`, `BlockMatMultAdd`, `Simple/...`, `Cannon/...`).
```console
ctest --preset release
# or run the tests directly, e.g. with 4 processes and only for Cannon's algorithm:
mpiexec -n 4 build/MatMultTests --gtest_filter='Cannon*'
```
You can also run a single multiplication with `mpiexec -n 4 build/MatMult --algorithm cannon --matrix-size 400 --verify`.
Use `--help` for all options.

## Experiments

3. Measure the running times on your machine. By default, this uses square numbers of processes up to the number of cores of your machine;
see `uv run eval.py run --help` for options (numbers of processes, local block sizes, algorithms, ...).
The output is written to `result.txt`.
```console
cmake --build --preset release --target run
# or
uv run eval.py run result.txt
```

4. Plot the results (`plot.pdf`). This also prints a table of the median running times.
```console
cmake --build --preset release --target plot
# or
uv run eval.py plot result.txt
```

## Submission

5. Use `cmake` to create the file `submission.zip` and **upload it to ILIAS**. It contains `matmult.hpp` and `plot.pdf`.
Creating it does not require your code to compile, so please submit even if not everything works;
you will get a warning if `plot.pdf` is missing or older than `matmult.hpp`.
```console
cmake --build --preset release --target submission
```

## Optional: Docker

If you cannot install the requirements on your machine, you can work inside a container instead.
The provided `Dockerfile` sets up Ubuntu 24.04 with all requirements.
This is optional; we recommend working directly on your machine, since measurements in a container
(in particular under Docker Desktop on macOS/Windows, which runs a virtual machine) are less meaningful.

Build the image once (takes a few minutes):
```console
docker build -t paralg - < Dockerfile
```
Then start a shell in the container from the task directory. The task directory is mounted at `/task`,
so you can edit `matmult.hpp` on your machine with your usual editor,
and the files created in the container (`build/`, `result.txt`, `plot.pdf`, `submission.zip`) end up in the task directory:
```console
docker run -it --rm --shm-size=1g --user "$(id -u):$(id -g)" -v "$PWD:/task" -w /task paralg bash
```
Inside the container, follow the steps above as usual. The container comes with Python and the required packages,
so use `python3 ./eval.py ...` instead of `uv run eval.py ...` there (the CMake targets `run` and `plot` work either way).
Do not mix building inside and outside the container in the same `build/` directory; delete `build/` when switching.
You can also use `podman` instead of `docker`; in the `run` command, replace `--user "$(id -u):$(id -g)"` with `--userns=keep-id`.

[^1]: https://cmake.org/download/
[^3]: https://github.com/kamping-site/kamping-v2

