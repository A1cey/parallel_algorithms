#pragma once

// Helpers shared by the benchmark runner (runner.cpp) and the tests
// (tests.cpp). You do not need to modify this file.

#include <concepts>
#include <cstddef>
#include <optional>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

#include <range/v3/all.hpp>


#include <kamping/v2/cart.hpp>
#include <kamping/v2/comm.hpp>

/// @brief Fills the range with uniformly distributed random numbers.
template <typename R>
  requires std::floating_point<ranges::range_value_t<R>> &&
           ranges::output_range<R, ranges::range_value_t<R>>
void fill_random(R &&range, std::mt19937::result_type seed) {
  using range_value_t = ranges::range_value_t<R>;
  std::mt19937 gen(seed);
  std::uniform_real_distribution<range_value_t> dist(0.0, 1.0);
  ranges::generate(range, [&]() { return dist(gen); });
}

/// @brief Fills the range with uniformly distributed random numbers in [0,
/// 100].
template <typename R>
  requires std::integral<ranges::range_value_t<R>> &&
           ranges::output_range<R, ranges::range_value_t<R>>
void fill_random(R &&range, std::mt19937::result_type seed) {
  using range_value_t = ranges::range_value_t<R>;
  std::mt19937 gen(seed);
  std::uniform_int_distribution<range_value_t> dist(0, 100);
  ranges::generate(range, [&]() { return dist(gen); });
}

/// @brief Creates a periodic 2D cartesian communicator from comm and the
/// communicators for the rows and columns of the process grid.
/// @return (cart_comm, row_comm, col_comm). The returned communicators own
/// (and free) the underlying MPI communicators.
inline auto construct_communicators_2d(kamping::v2::comm_view comm)
    -> std::tuple<kamping::v2::comm, kamping::v2::comm, kamping::v2::comm> {
  namespace v2 = kamping::v2;
  // a balanced, periodic 2D grid; reorder is false, so ranks are kept
  v2::comm cart_comm =
      v2::cart_create(comm, {{v2::auto_dim, true}, {v2::auto_dim, true}});
  v2::comm row_comm = cart_comm.cart_sub(1); // keep dimension 1 (columns)
  v2::comm col_comm = cart_comm.cart_sub(0); // keep dimension 0 (rows)
  return std::make_tuple(std::move(cart_comm), std::move(row_comm),
                         std::move(col_comm));
}

/// @brief Computes y = M * x for an n x n matrix M in row-major order.
template <typename T>
std::vector<T> mat_vec(std::vector<T> const &m, std::vector<T> const &x,
                       std::size_t n) {
  std::vector<T> y(n, T{0});
  for (std::size_t i = 0; i < n; i++) {
    for (std::size_t j = 0; j < n; j++) {
      y[i] += m[i * n + j] * x[j];
    }
  }
  return y;
}

/// @brief Freivalds' check whether C = C_0 + A * B for n x n matrices in
/// row-major order.
///
/// Uses C * x = C_0 * x + A * (B * x) for random vectors x, which only needs
/// matrix-vector products. For unsigned integers, arithmetic wraps around
/// modulo 2^w, so the comparison is exact. A wrong result is detected with
/// high probability.
/// @return The index of a wrong row of C, or std::nullopt if no error was
/// detected.
template <std::unsigned_integral T>
std::optional<std::size_t>
freivalds_check(std::vector<T> const &a, std::vector<T> const &b,
                std::vector<T> const &c, std::vector<T> const &c_initial,
                std::size_t n, std::mt19937::result_type seed,
                std::size_t trials = 3) {
  for (std::size_t trial = 0; trial < trials; trial++) {
    std::vector<T> x(n);
    fill_random(x, seed + trial);
    auto expected = mat_vec(a, mat_vec(b, x, n), n);
    auto const c_initial_x = mat_vec(c_initial, x, n);
    for (std::size_t i = 0; i < n; i++) {
      expected[i] += c_initial_x[i];
    }
    auto const actual = mat_vec(c, x, n);
    for (std::size_t i = 0; i < n; i++) {
      if (expected[i] != actual[i]) {
        return i;
      }
    }
  }
  return std::nullopt;
}
