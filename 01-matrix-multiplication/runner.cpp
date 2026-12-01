#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iostream>
#include <ostream>
#include <random>
#include <string>
#include <vector>

#include <CLI/CLI.hpp>
#include <fmt/core.h>
#include <fmt/ranges.h>
#include <kassert/kassert.hpp>


#include <kamping/v2/collectives/allreduce.hpp>
#include <kamping/v2/collectives/barrier.hpp>
#include <kamping/v2/comm.hpp>
#include <kamping/v2/environment.hpp>
#include <kamping/v2/views.hpp>

#include "./matmult.hpp"
#include "./matrix_scatter_gather.hpp"
#include "./matrix_utils.hpp"

struct Config {
  std::size_t matrix_size = 1000;
  std::mt19937::result_type seed = 42;
  std::size_t runs = 1;
  std::size_t warmup_runs = 1;
  bool verify = false;
  std::string algorithm = "gather";
};

using value_type = unsigned int;

template <typename A, typename B, typename C>
void run_algorithm(std::string const &algorithm, A &a_local, B &b_local,
                   C &c_local, std::size_t local_n,
                   kamping::v2::comm_view cart_comm,
                   kamping::v2::comm_view row_comm,
                   kamping::v2::comm_view col_comm) {
  if (algorithm == "gather") {
    dist_mat_mult_add_gather_on_root(a_local, b_local, c_local, local_n,
                                     cart_comm, row_comm, col_comm);
  } else if (algorithm == "simple") {
    dist_mat_mult_add_simple(a_local, b_local, c_local, local_n, cart_comm,
                             row_comm, col_comm);
  } else if (algorithm == "cannon") {
    dist_mat_mult_add_cannon(a_local, b_local, c_local, local_n, cart_comm,
                             row_comm, col_comm);
  }
}

/// @return true if verification was requested and failed.
bool run_experiment(Config const &config) {
  namespace v2 = kamping::v2;
  v2::comm_view comm = v2::comm_world();
  auto [cart_comm, row_comm, col_comm] = construct_communicators_2d(comm);
  bool const is_root = comm.rank() == 0;

  std::size_t const p = static_cast<std::size_t>(comm.size());
  std::size_t const p_sqrt = std::sqrt(p);
  if (p_sqrt * p_sqrt != p || config.matrix_size % p_sqrt != 0) {
    if (is_root) {
      fmt::println(stderr,
                   "The number of MPI processes ({}) has to be a square "
                   "number, and the matrix size ({}) has to be divisible by "
                   "its square root.",
                   p, config.matrix_size);
    }
    return true;
  }
  std::size_t const local_n = config.matrix_size / p_sqrt;

  std::vector<value_type> matrix_a_local(local_n * local_n);
  fill_random(matrix_a_local, config.seed + 2 * comm.rank());
  std::vector<value_type> matrix_b_local(local_n * local_n);
  fill_random(matrix_b_local, config.seed + 2 * comm.rank() + 1);
  // keep copies to check that the algorithms do not modify their input
  std::vector<value_type> const matrix_a_local_orig = matrix_a_local;
  std::vector<value_type> const matrix_b_local_orig = matrix_b_local;

  std::vector<value_type> matrix_c_local(local_n * local_n);
  for (std::size_t run = 0; run < config.warmup_runs + config.runs; run++) {
    std::fill(matrix_c_local.begin(), matrix_c_local.end(), value_type{0});
    v2::barrier(comm);
    auto const start = std::chrono::steady_clock::now();
    run_algorithm(config.algorithm, matrix_a_local, matrix_b_local,
                  matrix_c_local, local_n, cart_comm, row_comm, col_comm);
    v2::barrier(comm);
    auto const end = std::chrono::steady_clock::now();
    auto const duration_us =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start)
            .count();
    if (is_root && run >= config.warmup_runs) {
      fmt::println("LOG num_ranks={} size={} name={} run={} duration_us={}",
                   p, config.matrix_size, config.algorithm,
                   run - config.warmup_runs, duration_us);
    }
  }
  if (!config.verify) {
    return false;
  }

  if (is_root) {
    fmt::print("Verifying results... ");
  }
  int input_modified = matrix_a_local != matrix_a_local_orig ||
                       matrix_b_local != matrix_b_local_orig;
  v2::allreduce(v2::inplace, v2::views::ref_single(input_modified),
                std::logical_or<>{}, comm);
  if (input_modified) {
    if (is_root) {
      fmt::println("❌ FAILED");
      fmt::println("The input matrices A or B were modified. The algorithms "
                   "must not change their input.");
    }
    return true;
  }

  std::size_t const n = config.matrix_size;
  std::vector<value_type> matrix_a_global;
  std::vector<value_type> matrix_b_global;
  std::vector<value_type> matrix_c_global;
  if (is_root) {
    matrix_a_global.resize(n * n);
    matrix_b_global.resize(n * n);
    matrix_c_global.resize(n * n);
  }
  gather_matrix_2d(matrix_a_local, matrix_a_global, cart_comm);
  gather_matrix_2d(matrix_b_local, matrix_b_global, cart_comm);
  gather_matrix_2d(matrix_c_local, matrix_c_global, cart_comm);

  if (is_root) {
    std::vector<value_type> const zero(n * n, value_type{0});
    auto const wrong_row =
        freivalds_check(matrix_a_global, matrix_b_global, matrix_c_global,
                        zero, n, config.seed + 1000);
    if (wrong_row) {
      fmt::println("❌ FAILED");
      fmt::println("Row {} of C is wrong.", *wrong_row);
      return true;
    }
    fmt::println("✅ PASSED");
  }
  return false;
}

int main(int argc, char **argv) {
  kamping::v2::environment env;
  kamping::v2::comm_view comm = kamping::v2::comm_world();
  CLI::App app;
  app.description(
      "Distributed Matrix Multiplication Benchmark\n\n"
      "Multiplies two randomly generated square matrices using different "
      "distributed algorithms and measures the execution time.");
  app.option_defaults()->always_capture_default();
  Config config;
  app.add_option("--matrix-size", config.matrix_size,
                 "The side length of the (square) matrices");
  app.add_option("--seed", config.seed, "Random seed for matrix generation");
  app.add_option("--runs", config.runs, "Number of measured runs");
  app.add_option("--warmup-runs", config.warmup_runs,
                 "Number of unmeasured runs before the measured ones");
  app.add_flag("--verify", config.verify,
               "Verify the result and check that the input is not modified");
  app.add_option("--algorithm", config.algorithm,
                 "Matrix multiplication algorithm to use")
      ->check(CLI::IsMember({"gather", "simple", "cannon"}));

  try {
    app.parse(argc, argv);
  } catch (CLI::ParseError const &e) {
    if (comm.rank() == 0) {
      return app.exit(e, std::cout, std::cerr);
    }
    std::ostream null_ostream(nullptr);
    return app.exit(e, null_ostream, null_ostream);
  }
  bool const failed = run_experiment(config);
  return failed ? 1 : 0;
}
