// Tests for the functions in matmult.hpp. Run them with
//
//   ctest --preset release
//
// or only the tests of one subtask, e.g. `ctest --preset release -R Cannon`.
// Test suites: MatMultAdd, BlockMatMultAdd, Simple/DistMatMultAdd and
// Cannon/DistMatMultAdd (GatherBaseline uses your block_mat_mult_add).
// Each test executable is run with 1, 4 and 9 MPI processes. You do not need to
// modify this file, but feel free to add your own tests while developing.

#include <cmath>
#include <cstddef>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include <kamping/v2/collectives/bcast.hpp>
#include <kamping/v2/comm.hpp>
#include <kamping/v2/views.hpp>

#include "./matmult.hpp"
#include "./matrix_scatter_gather.hpp"
#include "./matrix_utils.hpp"

namespace v2 = kamping::v2;
using value_type = unsigned int;
using matrix = std::vector<value_type>;

namespace {

template <typename T = value_type>
std::vector<T> random_matrix(std::size_t size, std::mt19937::result_type seed) {
  std::vector<T> m(size);
  fill_random(m, seed);
  return m;
}

/// y = M * x for a rows x cols matrix M in row-major order.
matrix mat_vec_rect(matrix const &m, matrix const &x, std::size_t rows,
                    std::size_t cols) {
  matrix y(rows, 0);
  for (std::size_t i = 0; i < rows; i++) {
    for (std::size_t j = 0; j < cols; j++) {
      y[i] += m[i * cols + j] * x[j];
    }
  }
  return y;
}

/// Converts a matrix with block_rows x block_cols square blocks of side
/// block_side from the block layout (see block_mat_mult_add) to row-major
/// order.
matrix blocked_to_row_major(matrix const &blocked, std::size_t block_rows,
                            std::size_t block_cols, std::size_t block_side) {
  std::size_t const cols = block_cols * block_side;
  matrix result(blocked.size());
  for (std::size_t bi = 0; bi < block_rows; bi++) {
    for (std::size_t bj = 0; bj < block_cols; bj++) {
      std::size_t const block_offset =
          (bi * block_cols + bj) * block_side * block_side;
      for (std::size_t i = 0; i < block_side; i++) {
        for (std::size_t j = 0; j < block_side; j++) {
          result[(bi * block_side + i) * cols + bj * block_side + j] =
              blocked[block_offset + i * block_side + j];
        }
      }
    }
  }
  return result;
}

} // namespace

// --- mat_mult_add -----------------------------------------------------------

TEST(MatMultAdd, two_by_two) {
  matrix const a = {1, 2, 3, 4};
  matrix const b = {5, 6, 7, 8};
  matrix c = {1, 1, 1, 1};
  mat_mult_add(a, b, c, 2);
  EXPECT_EQ(c, (matrix{20, 23, 44, 51}));
}

TEST(MatMultAdd, three_by_three) {
  matrix const a = {1, 2, 0, 0, 1, 3, 4, 0, 1};
  matrix const b = {2, 0, 1, 1, 3, 0, 0, 1, 2};
  matrix c(9, 0);
  mat_mult_add(a, b, c, 3);
  EXPECT_EQ(c, (matrix{4, 6, 1, 1, 6, 6, 8, 1, 6}));
}

TEST(MatMultAdd, random_matrices_and_input_unchanged) {
  std::size_t const n = 37;
  matrix const a = random_matrix(n * n, 1);
  matrix const b = random_matrix(n * n, 2);
  matrix const c_initial = random_matrix(n * n, 3);
  matrix a_copy = a;
  matrix b_copy = b;
  matrix c = c_initial;
  mat_mult_add(a_copy, b_copy, c, n);
  EXPECT_EQ(a_copy, a) << "A was modified";
  EXPECT_EQ(b_copy, b) << "B was modified";
  auto const wrong_row = freivalds_check(a, b, c, c_initial, n, 4);
  EXPECT_FALSE(wrong_row.has_value()) << "row " << *wrong_row << " is wrong";
}

// --- block_mat_mult_add -----------------------------------------------------

class BlockMatMultAdd
    : public ::testing::TestWithParam<
          std::tuple<std::size_t, std::size_t, std::size_t>> {};

TEST_P(BlockMatMultAdd, random_matrices) {
  auto const [n, m, block_side] = GetParam();
  std::size_t const block_elems = block_side * block_side;
  matrix const a = random_matrix(n * m * block_elems, 10);
  matrix const b = random_matrix(m * n * block_elems, 11);
  matrix const c_initial = random_matrix(n * n * block_elems, 12);
  matrix a_copy = a;
  matrix b_copy = b;
  matrix c = c_initial;
  block_mat_mult_add(a_copy, b_copy, c, n, m, block_side);
  EXPECT_EQ(a_copy, a) << "A was modified";
  EXPECT_EQ(b_copy, b) << "B was modified";

  // Freivalds' check on the row-major versions of the matrices:
  // C * x == C_initial * x + A * (B * x)
  std::size_t const rows = n * block_side; // rows of A and C
  std::size_t const inner = m * block_side; // columns of A, rows of B
  matrix const a_rm = blocked_to_row_major(a, n, m, block_side);
  matrix const b_rm = blocked_to_row_major(b, m, n, block_side);
  matrix const c_rm = blocked_to_row_major(c, n, n, block_side);
  matrix const c_initial_rm = blocked_to_row_major(c_initial, n, n, block_side);
  for (std::mt19937::result_type seed = 0; seed < 3; seed++) {
    matrix const x = random_matrix(rows, 100 + seed);
    matrix expected =
        mat_vec_rect(a_rm, mat_vec_rect(b_rm, x, inner, rows), rows, inner);
    matrix const c_initial_x = mat_vec_rect(c_initial_rm, x, rows, rows);
    for (std::size_t i = 0; i < rows; i++) {
      expected[i] += c_initial_x[i];
    }
    ASSERT_EQ(mat_vec_rect(c_rm, x, rows, rows), expected);
  }
}

INSTANTIATE_TEST_SUITE_P(
    Shapes, BlockMatMultAdd,
    ::testing::Values(std::make_tuple(1, 1, 4), std::make_tuple(2, 2, 3),
                      std::make_tuple(2, 3, 2), std::make_tuple(3, 1, 2),
                      std::make_tuple(1, 4, 3), std::make_tuple(3, 3, 1)),
    [](auto const &info) {
      return "n" + std::to_string(std::get<0>(info.param)) + "_m" +
             std::to_string(std::get<1>(info.param)) + "_block" +
             std::to_string(std::get<2>(info.param));
    });

// --- distributed algorithms -------------------------------------------------

class DistMatMultAdd
    : public ::testing::TestWithParam<std::tuple<std::string, std::size_t>> {};

/// Runs the given distributed algorithm on random matrices with value type T
/// and checks the result and that the input is not modified.
template <typename T>
void check_dist_mat_mult_add(std::string const &algorithm,
                             std::size_t local_n) {
  using matrix_t = std::vector<T>;
  v2::comm_view comm = v2::comm_world();
  std::size_t const p = static_cast<std::size_t>(comm.size());
  std::size_t const p_sqrt = std::sqrt(p);
  if (p_sqrt * p_sqrt != p) {
    GTEST_SKIP() << "number of processes is not a square number";
  }
  auto [cart_comm, row_comm, col_comm] = construct_communicators_2d(comm);
  std::size_t const local_elems = local_n * local_n;
  auto const rank = static_cast<std::mt19937::result_type>(comm.rank());
  matrix_t const a_local = random_matrix<T>(local_elems, 3 * rank);
  matrix_t const b_local = random_matrix<T>(local_elems, 3 * rank + 1);
  matrix_t const c_local_initial = random_matrix<T>(local_elems, 3 * rank + 2);
  matrix_t a_copy = a_local;
  matrix_t b_copy = b_local;
  matrix_t c_local = c_local_initial;

  if (algorithm == "gather") {
    dist_mat_mult_add_gather_on_root(a_copy, b_copy, c_local, local_n,
                                     cart_comm, row_comm, col_comm);
  } else if (algorithm == "simple") {
    dist_mat_mult_add_simple(a_copy, b_copy, c_local, local_n, cart_comm,
                             row_comm, col_comm);
  } else {
    dist_mat_mult_add_cannon(a_copy, b_copy, c_local, local_n, cart_comm,
                             row_comm, col_comm);
  }

  EXPECT_EQ(a_copy, a_local) << "local part of A was modified";
  EXPECT_EQ(b_copy, b_local) << "local part of B was modified";

  std::size_t const n = local_n * p_sqrt;
  matrix_t a, b, c, c_initial;
  if (comm.rank() == 0) {
    a.resize(n * n);
    b.resize(n * n);
    c.resize(n * n);
    c_initial.resize(n * n);
  }
  gather_matrix_2d(a_local, a, cart_comm);
  gather_matrix_2d(b_local, b, cart_comm);
  gather_matrix_2d(c_local, c, cart_comm);
  gather_matrix_2d(c_local_initial, c_initial, cart_comm);
  long wrong_row = -1;
  if (comm.rank() == 0) {
    if (auto const row = freivalds_check(a, b, c, c_initial, n, 42)) {
      wrong_row = static_cast<long>(*row);
    }
  }
  v2::bcast(v2::views::ref_single(wrong_row), 0, comm);
  EXPECT_EQ(wrong_row, -1) << "row " << wrong_row << " of C is wrong";
}

TEST_P(DistMatMultAdd, random_matrices) {
  auto const [algorithm, local_n] = GetParam();
  check_dist_mat_mult_add<value_type>(algorithm, local_n);
}

auto dist_test_name(
    ::testing::TestParamInfo<std::tuple<std::string, std::size_t>> const &info) {
  return "local_n" + std::to_string(std::get<1>(info.param));
}

// The baseline is given, but it uses block_mat_mult_add.
INSTANTIATE_TEST_SUITE_P(
    GatherBaseline, DistMatMultAdd,
    ::testing::Combine(::testing::Values("gather"),
                       ::testing::Values(1, 5, 16)),
    dist_test_name);
INSTANTIATE_TEST_SUITE_P(
    Simple, DistMatMultAdd,
    ::testing::Combine(::testing::Values("simple"),
                       ::testing::Values(1, 5, 16)),
    dist_test_name);
INSTANTIATE_TEST_SUITE_P(
    Cannon, DistMatMultAdd,
    ::testing::Combine(::testing::Values("cannon"),
                       ::testing::Values(1, 5, 16)),
    dist_test_name);
