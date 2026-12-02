#pragma once

#include <cstddef>
#include <kamping/v2/cart.hpp>
#include <kamping/v2/collectives/allgather.hpp>
#include <kamping/v2/collectives/gather.hpp>
#include <kamping/v2/p2p/sendrecv_replace.hpp>
#include <range/v3/range/access.hpp>
#include <range/v3/view/subrange.hpp>
#include <vector>

#include <fmt/core.h>
#include <fmt/ranges.h>
#include <kassert/kassert.hpp>
#include <range/v3/all.hpp>

#include <mpi.h>

#include <kamping/v2.hpp>

// Note: The interfaces are defined in terms of ranges to allow for
// flexibility in the underlying container types.
// This also allows for easy integration with the Range-V3 library.
// The only requirement is that the ranges support random access
// via the subscript operator [] and that the types are compatible for
// matrix multiplication.
// You can find the necessary concepts in matrix_concepts.hpp.
//
// IMPORTANT: The input matrices A and B must not be modified by any of the
// functions below (they are only required to be input ranges). Only C is an
// output. If you need modified copies of the input, e.g., for Cannon's
// algorithm, use temporary buffers. `MatMult --verify` checks this.
#include "./matrix_concepts.hpp"

/// @brief Performs the matrix operation C += A * B for square matrices of size
/// n x n.
/// @tparam A Type of the first input matrix range.
/// @tparam B Type of the second input matrix range.
/// @tparam C Type of the output matrix range.
/// @param a The first input matrix range.
/// @param b The second input matrix range.
/// @param c The output matrix range.
/// @param n The side length of the square matrices.
///
/// Matrices are represented as 1D ranges in row-major order, i.e., the entry
/// in row i and column j of A is a[i * n + j].
template <typename A, typename B, typename C>
  requires compatible_matrices<A, B, C>
void mat_mult_add(A &&a, B &&b, C &&c, std::size_t n) {
  KASSERT(ranges::size(a) == n * n, "Matrix A has wrong size");
  KASSERT(ranges::size(b) == a.size(), "Matrix B has wrong size");
  KASSERT(ranges::size(c) == a.size(), "Matrix C has wrong size");

  // TODO: Implement sequential matrix multiplication, adding the result to c.

  for (std::size_t i = 0; i < n; i++) {
    for (std::size_t k = 0; k < n; k++) {
      for (std::size_t j = 0; j < n; j++) {
        c[i * n + j] += a[i * n + k] * b[k * n + j];
      }
    }
  }
}

/// @brief Performs the block matrix operation C += A * B for block matrices.
///
/// A is divided into n x m blocks, B into m x n blocks, and C into n x n
/// blocks. Each block is a square matrix with side length block_side, i.e.,
/// it consists of block_side * block_side elements.
///
/// Block layout: the blocks of a matrix are stored contiguously, one after
/// another, in row-major order of the blocks. Each block itself is stored in
/// row-major order (as in mat_mult_add). For example, a matrix with 2 x 2
/// blocks
///
///   | X Y |
///   | Z W |
///
/// is stored as [X, Y, Z, W], where each of X, Y, Z, W occupies
/// block_side * block_side consecutive elements. Note that this is *not* the
/// same as storing the whole matrix in row-major order.
/// This is the layout you get when gathering the local blocks of all
/// processes (see dist_mat_mult_add_gather_on_root below).
///
/// @tparam A Type of the first input matrix range.
/// @tparam B Type of the second input matrix range.
/// @tparam C Type of the output matrix range.
/// @param a The first input matrix range.
/// @param b The second input matrix range.
/// @param c The output matrix range.
/// @param n The number of block rows in A and C (and block columns in B and
/// C).
/// @param m The number of block columns in A and block rows in B.
/// @param block_side The side length of each (square) block.
template <typename A, typename B, typename C>
  requires compatible_matrices<A, B, C>
void block_mat_mult_add(A &&a, B &&b, C &&c, std::size_t n, std::size_t m,
                        std::size_t block_side) {
  KASSERT(ranges::size(a) == n * m * block_side * block_side,
          "Matrix A has wrong size");
  KASSERT(ranges::size(b) == m * n * block_side * block_side,
          "Matrix B has wrong size");
  KASSERT(ranges::size(c) == n * n * block_side * block_side,
          "Matrix C has wrong size");
  // TODO: Implement the blocked matrix multiplication algorithm
  // according to the documentation. Also see Program 5.3 in the excerpt from
  // "Introduction to Parallel Computing".
  // Keep in mind that this should support arbitrary n x m block matrices.
  // Hint: mat_mult_add accepts any random access range, e.g., a view on a
  // single block.

  // index of a block(row,col) = (row * block_cols + col) * block_size
  // where block_cols = num of block columns in matrix -> A: m, B: n, C: n
  // block_size = length of block in array -> block_side^2

  const std::size_t block_size = block_side * block_side;

  auto block = [&](std::size_t idx, auto &range) {
    auto start =
        ranges::begin(range) + static_cast<std::ptrdiff_t>(idx * block_size);
    return ranges::subrange(start,
                            start + static_cast<std::ptrdiff_t>(block_size));
  };

  for (std::size_t i = 0; i < n; i++) {
    for (std::size_t j = 0; j < n; j++) {
      auto c_block = block(i * n + j, c);

      for (std::size_t k = 0; k < m; k++) {
        const auto a_block = block(i * m + k, a);
        const auto b_block = block(k * n + j, b);
        mat_mult_add(a_block, b_block, c_block, block_side);
      }
    }
  }
}

/// @brief Naive implementation of distributed matrix multiplication.
/// This function gathers the full matrices A and B on the root process,
/// performs the matrix multiplication C += A * B on the root process, and
/// then scatters the resulting matrix C back to all processes.
/// @tparam A Type of the first input local matrix range.
/// @tparam B Type of the second input local matrix range.
/// @tparam C Type of the output local matrix range.
/// @param a_local The local matrix range of A on each process.
/// @param b_local The local matrix range of B on each process.
/// @param c_local The local matrix range of C on each process.
/// @param local_n The side length of the local square matrices.
/// @param cart_comm A communicator with a 2D cartesian topology matching the
/// distribution of the matrices.
/// @param row_comm A communicator containing all processes in the same row of
/// the cartesian topology.
/// @param col_comm A communicator containing all processes in the same column
/// of the cartesian topology.
///
template <typename A, typename B, typename C>
  requires compatible_matrices<A, B, C> && mpi_type<ranges::range_value_t<A>>
void dist_mat_mult_add_gather_on_root(A &&a_local, B &&b_local, C &&c_local,
                                      std::size_t local_n,
                                      kamping::v2::comm_view cart_comm,
                                      kamping::v2::comm_view row_comm,
                                      kamping::v2::comm_view col_comm) {
  namespace v2 = kamping::v2;
  KASSERT(ranges::size(a_local) == local_n * local_n,
          "Local matrix A has wrong size");
  KASSERT(ranges::size(b_local) == a_local.size(),
          "Local matrix B has wrong size");
  KASSERT(ranges::size(c_local) == a_local.size(),
          "Local matrix C has wrong size");
  KASSERT(col_comm.size() == row_comm.size(),
          "Row and column communicators must have the same size");
  KASSERT(cart_comm.size() == row_comm.size() * col_comm.size(),
          "Cartesian communicator size must match the product of row and "
          "column communicator sizes");
  using value_type = ranges::range_value_t<A>;
  bool const is_root = cart_comm.rank() == 0;
  std::size_t const p = static_cast<std::size_t>(cart_comm.size());
  std::vector<value_type> a_full;
  std::vector<value_type> b_full;
  std::vector<value_type> c_full;
  if (is_root) {
    a_full.resize(p * a_local.size());
    b_full.resize(p * b_local.size());
    c_full.resize(p * c_local.size());
  }
  // The local blocks are gathered in rank order, which results in the block
  // layout described at block_mat_mult_add.
  v2::gather(a_local, a_full, cart_comm);
  v2::gather(b_local, b_full, cart_comm);
  if (is_root) {
    block_mat_mult_add(a_full, b_full, c_full,
                       static_cast<std::size_t>(row_comm.size()),
                       static_cast<std::size_t>(col_comm.size()), local_n);
  }
  std::vector<value_type> temp_c_local(c_local.size(), value_type{0});
  v2::scatter(c_full, temp_c_local, cart_comm);
  for (std::size_t i = 0; i < c_local.size(); i++) {
    c_local[i] += temp_c_local[i];
  }
}

/// @brief Simple implementation of distributed matrix multiplication.
///
/// This function performs the matrix multiplication C += A * B
/// by allgathering the necessary rows and columns of A and B to each process.
/// Each process computes its local contribution to C and adds it to its local
/// matrix C.
///
/// @tparam A Type of the first input local matrix range.
/// @tparam B Type of the second input local matrix range.
/// @tparam C Type of the output local matrix range.
/// @param a_local The local matrix range of A on each process.
/// @param b_local The local matrix range of B on each process.
/// @param c_local The local matrix range of C on each process.
/// @param local_n The side length of the local square matrices.
/// @param cart_comm A communicator with a 2D cartesian topology matching the
/// distribution of the matrices.
/// @param row_comm A communicator containing all processes in the same row of
/// the cartesian topology.
/// @param col_comm A communicator containing all processes in the same column
/// of the cartesian topology.
///
template <typename A, typename B, typename C>
  requires compatible_matrices<A, B, C> && mpi_type<ranges::range_value_t<A>>
void dist_mat_mult_add_simple(A &&a_local, B &&b_local, C &&c_local,
                              std::size_t local_n,
                              kamping::v2::comm_view cart_comm,
                              kamping::v2::comm_view row_comm,
                              kamping::v2::comm_view col_comm) {
  KASSERT(ranges::size(a_local) == local_n * local_n,
          "Local matrix A has wrong size");
  KASSERT(ranges::size(b_local) == a_local.size(),
          "Local matrix B has wrong size");
  KASSERT(ranges::size(c_local) == a_local.size(),
          "Local matrix C has wrong size");
  KASSERT(col_comm.size() == row_comm.size(),
          "Row and column communicators must have the same size");
  KASSERT(cart_comm.size() == row_comm.size() * col_comm.size(),
          "Cartesian communicator size must match the product of row and "
          "column communicator sizes");
  // TODO: Implement the simple distributed matrix multiplication algorithm
  // presented in the lecture (slide 69), Chap. 5.4.1 in "Introduction to
  // Parallel Computing".
  //
  // You can either use the KaMPIng-v2 library for communication (see
  // dist_mat_mult_add_gather_on_root above for an example) or use plain MPI
  // calls. In the latter case, you can access the raw MPI communicator via
  // comm.mpi_handle(). To get a matching MPI_Datatype for a type T, you
  // can use kamping::v2::builtin_datatype<T>(). KaMPIng-v2 will
  // handle type mapping automatically.
  //
  // You can either use the cartesian communicator or the row and column
  // communicators, you may not need all three.
  // Hint: the block matrix multiplication function implemented above might be
  // useful here.

  namespace v2 = kamping::v2;

  using value_type = ranges::range_value_t<A>;
  const std::size_t block_size = local_n * local_n;
  const std::size_t q =
      static_cast<std::size_t>(row_comm.size()); // sqrt(p) / row-/col-len

  // get the entire row and column
  std::vector<value_type> a_row(q * block_size);
  std::vector<value_type> b_col(q * block_size);

  v2::allgather(a_local, a_row, row_comm);
  v2::allgather(b_local, b_col, col_comm);

  // C(i,j) += A(i,k) * B(k,j): block mul of a 1xq matrix with a qx1 matrix
  // resulting in a 1x1 matrix.
  block_mat_mult_add(a_row, b_col, c_local, 1, q, local_n);
}

/// @brief Implementation of distributed matrix multiplication using Cannon's
/// algorithm.
///
/// This function performs the matrix multiplication C += A * B using Cannon's
/// algorithm. Each process computes its local contribution to C and adds it
/// to its local matrix C.
///
/// @tparam A Type of the first input local matrix range.
/// @tparam B Type of the second input local matrix range.
/// @tparam C Type of the output local matrix range.
/// @param a_local The local matrix range of A on each process.
/// @param b_local The local matrix range of B on each process.
/// @param c_local The local matrix range of C on each process.
/// @param local_n The side length of the local square matrices.
/// @param cart_comm A communicator with a 2D cartesian topology matching the
/// distribution of the matrices.
/// @param row_comm A communicator containing all processes in the same row of
/// the cartesian topology.
/// @param col_comm A communicator containing all processes in the same column
/// of the cartesian topology.
template <typename A, typename B, typename C>
  requires compatible_matrices<A, B, C> && mpi_type<ranges::range_value_t<A>>
void dist_mat_mult_add_cannon(A &&a_local, B &&b_local, C &&c_local,
                              std::size_t local_n,
                              kamping::v2::comm_view cart_comm,
                              kamping::v2::comm_view row_comm,
                              kamping::v2::comm_view col_comm) {
  KASSERT(ranges::size(a_local) == local_n * local_n,
          "Local matrix A has wrong size");
  KASSERT(ranges::size(b_local) == a_local.size(),
          "Local matrix B has wrong size");
  KASSERT(ranges::size(c_local) == a_local.size(),
          "Local matrix C has wrong size");
  KASSERT(col_comm.size() == row_comm.size(),
          "Row and column communicators must have the same size");
  KASSERT(cart_comm.size() == row_comm.size() * col_comm.size(),
          "Cartesian communicator size must match the product of row and "
          "column communicator sizes");
  // TODO: Implement Cannon's algorithm for distributed matrix
  // multiplication (see Chap. 5.4.2 of "Introduction to Parallel Computing").
  //
  // You can either use the KaMPIng-v2 library for communication (see
  // dist_mat_mult_add_gather_on_root above for an example) or use plain MPI
  // calls. In the latter case, you can access the raw MPI communicator via
  // comm.mpi_handle(). To get a matching MPI_Datatype for a type T, you
  // can use kamping::v2::builtin_datatype<T>(). KaMPIng-v2 will
  // handle type mapping automatically.
  //
  // You can either use the cartesian communicator or the row and column
  // communicators, you may not need all three.
  // Remember that a_local and b_local must not be modified.
  // Hint: in each step, every process multiplies two local blocks, so the
  // local matrix multiplication mat_mult_add is useful here.

  namespace v2 = kamping::v2;

  using value_type = ranges::range_value_t<A>;
  const std::size_t block_size = local_n * local_n;
  const int q = row_comm.size(); // sqrt(p) / row-/col-len

  std::vector<value_type> a_buf(block_size);
  std::vector<value_type> b_buf(block_size);
  ranges::copy(a_local, a_buf.begin());
  ranges::copy(b_local, b_buf.begin());

  auto shift = [&](std::vector<value_type> &buf, int dim, int disp) {
    auto [source, dest] = v2::cart_shift(cart_comm, dim, disp);
    v2::sendrecv_replace(buf, dest, source, cart_comm);
  };
  auto shift_row_left = [&](int step) { shift(a_buf, 1, -step); };
  auto shift_col_up = [&](int step) { shift(b_buf, 0, -step); };

  // Initial alignment (skipped for col/row 0 because it would shift by 0 which
  // is unnecessary)
  int coords[2];
  MPI_Cart_coords(cart_comm.mpi_handle(), cart_comm.rank(), 2, coords);
  const int curr_row = coords[0];
  const int curr_col = coords[1];

  if (curr_row != 0) {
    shift_row_left(curr_row);
  }
  if (curr_col != 0) {
    shift_col_up(curr_col);
  }

  // mul_add and shift loop
  for (int i = 1; i < q; i++) {
    mat_mult_add(a_buf, b_buf, c_local, local_n);
    shift_row_left(1);
    shift_col_up(1);
  }

  // final mul_add
  mat_mult_add(a_buf, b_buf, c_local, local_n);
}
