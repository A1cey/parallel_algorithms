#pragma once

#include <cmath>
#include <cstddef>
#include <ranges>
#include <vector>

#include <kamping/v2/buffer.hpp>
#include <kamping/v2/cart.hpp>
#include <kamping/v2/collectives/bcast.hpp>
#include <kamping/v2/comm.hpp>
#include <kamping/v2/completion.hpp>
#include <kamping/v2/datatype.hpp>
#include <kamping/v2/p2p/irecv.hpp>
#include <kamping/v2/p2p/isend.hpp>
#include <kamping/v2/request.hpp>
#include <kamping/v2/views.hpp>
#include <kassert/kassert.hpp>

#include "./matrix_concepts.hpp"

namespace detail {
/// @brief Checks that the communicator has a square 2D cartesian topology and
/// returns the number of processes per dimension.
inline int square_grid_side(kamping::v2::comm_view cart_comm) {
  KASSERT(cart_comm.topology() == kamping::v2::topology::cart,
          "Communicator must have a cartesian topology");
  KASSERT(kamping::v2::cartdim(cart_comm) == 2,
          "Communicator must be 2D cartesian");
  auto const [rows, cols] = kamping::v2::cart_dims<2>(cart_comm);
  KASSERT(rows.procs == cols.procs, "Communicator must be square");
  return rows.procs;
}

/// @brief Creates the committed MPI datatype describing the block of the
/// global matrix owned by `rank` in a 2D block distribution over the square
/// process grid `cart_comm`. The datatype is freed when the returned object is
/// destroyed.
template <typename T>
kamping::v2::datatype block_type(int rank, std::size_t matrix_size,
                                 int grid_side,
                                 kamping::v2::comm_view cart_comm) {
  namespace v2 = kamping::v2;
  int const n = static_cast<int>(matrix_size);
  return v2::type_create_darray({{n, v2::distribution::block, grid_side},
                                 {n, v2::distribution::block, grid_side}},
                                v2::builtin_datatype<T>(), rank, cart_comm)
      .commit();
}
} // namespace detail

/// @brief Scatters a 2D matrix from the root process to all processes in a
/// Cartesian communicator.
/// @tparam A Type of the global matrix range.
/// @tparam A_local Type of the local matrix range.
/// @param a The global matrix range to scatter from the root process.
/// @param a_local The local matrix range to scatter into on each process.
/// @param cart_comm The 2D Cartesian communicator used for scattering.
///
/// This function scatters a 2D matrix from the root process to all processes
/// in a Cartesian communicator. It assumes that the local matrices are square
/// and that the global matrix is also square. The function uses MPI derived
/// datatypes to efficiently scatter the matrix data.
template <matrix_range A, matrix_range A_local>
  requires std::ranges::output_range<A_local, std::ranges::range_value_t<A>> &&
           mpi_type<std::ranges::range_value_t<A>>
void scatter_matrix_2d(A &&a, A_local &&a_local,
                       kamping::v2::comm_view cart_comm) {
  namespace v2 = kamping::v2;
  namespace views = kamping::v2::views;
  using value_type = std::ranges::range_value_t<A>;
  v2::request_vector requests;
  std::vector<kamping::v2::datatype> types;
  std::size_t local_matrix_size = 0;
  if (cart_comm.rank() == 0) {
    int const grid_side = detail::square_grid_side(cart_comm);
    std::size_t matrix_size = std::sqrt(std::ranges::size(a));
    KASSERT(matrix_size * matrix_size == std::ranges::size(a),
            "Global matrix must be square");
    local_matrix_size = matrix_size / grid_side;
    KASSERT(std::ranges::size(a_local) >= local_matrix_size * local_matrix_size,
            "Local matrix is too small to receive scattered data");
    for (int rank = 0; rank < cart_comm.size(); rank++) {
      types.push_back(detail::block_type<value_type>(rank, matrix_size,
                                                     grid_side, cart_comm));
      v2::isend(requests.emplace_back(),
                a | views::with_type(types.back()) | views::with_count(1),
                rank, cart_comm);
    }
  }
  v2::bcast(views::ref_single(local_matrix_size), 0, cart_comm);
  v2::irecv(requests.emplace_back(),
            a_local | views::with_count(static_cast<std::ptrdiff_t>(
                          local_matrix_size * local_matrix_size)),
            0, cart_comm);
  v2::waitall(requests);
}

/// @brief Gathers a distributed 2D matrix from all processes to the root
/// process.
/// @tparam A_local Type of the local matrix range.
/// @tparam A Type of the global matrix range.
/// @param a_local The local matrix range to gather from each process.
/// @param a The global matrix range to gather into on the root process.
/// @param cart_comm The 2D Cartesian communicator used for gathering.
///
/// This function gathers a distributed 2D matrix from all processes in a
/// Cartesian communicator to the root process. It assumes that the local
/// matrices are square and that the global matrix is also square. The function
/// uses MPI derived datatypes to efficiently gather the matrix data.
template <matrix_range A_local, matrix_range A>
  requires std::ranges::output_range<A, std::ranges::range_value_t<A_local>> &&
           mpi_type<std::ranges::range_value_t<A>>
void gather_matrix_2d(A_local &&a_local, A &&a,
                      kamping::v2::comm_view cart_comm) {
  namespace v2 = kamping::v2;
  namespace views = kamping::v2::views;
  using value_type = std::ranges::range_value_t<A>;
  std::size_t local_matrix_size = std::sqrt(std::ranges::size(a_local));
  KASSERT(local_matrix_size * local_matrix_size == std::ranges::size(a_local),
          "Local matrix must be square");
  v2::request_vector requests;
  std::vector<kamping::v2::datatype> types;
  if (cart_comm.rank() == 0) {
    int const grid_side = detail::square_grid_side(cart_comm);
    std::size_t matrix_size = local_matrix_size * grid_side;
    KASSERT(std::ranges::size(a) >= matrix_size * matrix_size,
            "Receive buffer is too small to gather the full matrix");
    for (int rank = 0; rank < cart_comm.size(); rank++) {
      types.push_back(detail::block_type<value_type>(rank, matrix_size,
                                                     grid_side, cart_comm));
      v2::irecv(requests.emplace_back(),
                a | views::with_type(types.back()) | views::with_count(1),
                rank, cart_comm);
    }
  }
  v2::isend(requests.emplace_back(), a_local, 0, cart_comm);
  v2::waitall(requests);
}
