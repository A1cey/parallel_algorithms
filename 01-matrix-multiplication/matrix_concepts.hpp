#pragma once

#include <concepts>
#include <type_traits>
#include <tuple>

#include <range/v3/all.hpp>


#include <kamping/v2/buffer.hpp>

/// @brief Concept to check if a type T has a corresponding builtin
/// MPI_Datatype (e.g., MPI_INT for int). You can obtain it via
/// kamping::v2::builtin_datatype<T>().
template <typename T>
concept mpi_type = kamping::v2::builtin_mpi_type<T>;

/// @brief Concept to check if a range R represents a matrix in row-major order.
/// A matrix range must support random access and have a known size.
template <typename R>
concept matrix_range = ranges::random_access_range<R> && ranges::sized_range<R>;

/// @brief Concept to check if all ranges R... have the same value type.
template <typename... R>
concept all_same_value_type =
    (std::same_as<
         ranges::range_value_t<R>,
         ranges::range_value_t<std::tuple_element_t<0, std::tuple<R...>>>> &&
     ...);

/// @brief Concept to check if a type T supports arithmetic operations, i.e.,
/// add-assign and multiplication.
template <typename T>
concept arithmetic = requires(T a, T b) {
  { a += b } -> std::same_as<T &>;
  { a * b } -> std::same_as<T>;
};

/// @brief Concept to check if three matrix ranges A, B, and C are compatible
/// for matrix multiplication C += A * B.
/// This requires that A, B, and C are matrix ranges, have the same value type
/// and that the value type supports arithmetic operations.
template <typename A, typename B, typename C>
concept compatible_matrices =
  matrix_range<A> && matrix_range<B> && matrix_range<C> &&
  ranges::input_range<A> && ranges::input_range<B> && ranges::output_range<C, ranges::range_value_t<A>> &&
  all_same_value_type<A, B, C> && arithmetic<ranges::range_value_t<A>>;
