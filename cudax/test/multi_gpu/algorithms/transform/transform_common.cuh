//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef CUDAX_TEST_MULTI_GPU_ALGORITHMS_TRANSFORM_TRANSFORM_COMMON_CUH
#define CUDAX_TEST_MULTI_GPU_ALGORITHMS_TRANSFORM_TRANSFORM_COMMON_CUH

#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/random>
#include <cuda/std/span>

#include <algorithm>
#include <vector>

#include <nccl_test_common.h>

#include <c2h/catch2_test_helper.h>

namespace transform_test_util
{
// `transform` applies a unary operator per element, so the value type only needs to be
// constructible from an integer, transformable on the device, and equality comparable for the
// final `Equals` check.
using custom_value_t  = c2h::custom_type_t<c2h::equal_comparable_t, c2h::accumulateable_t>;
using transform_types = c2h::type_list<int, cuda::std::int64_t, double, custom_value_t>;

template <class T>
[[nodiscard]] inline T make_value(const cuda::std::int64_t key)
{
  return static_cast<T>(key);
}

// `custom_value_t` has no converting constructor, so its members are set by hand. Both members
// carry the same number, which keeps the host reference and the device result comparable.
template <>
[[nodiscard]] inline custom_value_t make_value<custom_value_t>(const cuda::std::int64_t key)
{
  custom_value_t result{};

  result.key = static_cast<cuda::std::size_t>(key);
  result.val = static_cast<cuda::std::size_t>(key);
  return result;
}

// The operator under test. It is a doubling, which is not the identity, so an implementation that
// only copied the input to the output would fail. `custom_value_t` supports `+`, so one operator
// covers every type in `transform_types`.
struct double_it
{
  template <class T>
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr T operator()(const T& value) const
  {
    return value + value;
  }
};

// A second operator with a different type, to make sure nothing hardcodes the operator used above.
struct negate_it
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int operator()(const int& value) const
  {
    return -value;
  }
};

[[nodiscard]] inline cuda::std::minstd_rand make_rng(const c2h::seed_t& seed)
{
  return cuda::std::minstd_rand(static_cast<cuda::std::minstd_rand::result_type>(seed.get()));
}

// The values stay small and non-negative so that `double_it` cannot overflow any type in
// `transform_types`. `custom_value_t` holds its members as `std::size_t`, so a negative value
// would wrap and make the host reference harder to read for no added coverage.
template <class T, class RNG>
void fill_random(std::vector<T>& local, cuda::std::size_t count, RNG& rng)
{
  cuda::std::uniform_int_distribution<cuda::std::int64_t> dist{0, 1'000'000};

  local.resize(count);
  std::generate(local.begin(), local.end(), [&] {
    return make_value<T>(dist(rng));
  });
}

// One device buffer per local rank, each allocated on that rank's device and stream.
template <class T>
[[nodiscard]] std::vector<cuda::device_buffer<T>> make_device_inputs(
  cuda::std::span<cudax::nccl_communicator_ref> comms,
  cuda::std::span<const cuda::stream_ref> streams,
  const std::vector<std::vector<T>>& inputs)
{
  std::vector<cuda::device_buffer<T>> ret;

  ret.reserve(comms.size());
  for (cuda::std::size_t rank = 0; rank < comms.size(); ++rank)
  {
    ret.emplace_back(
      cuda::make_device_buffer<T>(streams[rank], comms[rank].logical_device().underlying_device(), inputs[rank]));
  }
  return ret;
}

// The outputs have the same shape as the inputs. They are left uninitialized because `transform`
// writes every element it is given.
template <class T>
[[nodiscard]] std::vector<cuda::device_buffer<T>> make_device_outputs(
  cuda::std::span<cudax::nccl_communicator_ref> comms,
  cuda::std::span<const cuda::stream_ref> streams,
  const std::vector<std::vector<T>>& inputs)
{
  std::vector<cuda::device_buffer<T>> ret;

  ret.reserve(comms.size());
  for (cuda::std::size_t rank = 0; rank < comms.size(); ++rank)
  {
    ret.emplace_back(cuda::make_device_buffer<T>(
      streams[rank], comms[rank].logical_device().underlying_device(), inputs[rank].size(), cuda::no_init));
  }
  return ret;
}

// `transform` is rank-local: rank `r` reads only its own input, so the reference is computed one
// rank at a time.
template <class T, class Op>
[[nodiscard]] std::vector<T> reference_for_rank(const std::vector<T>& input, Op op)
{
  std::vector<T> ret;

  ret.reserve(input.size());
  for (const auto& value : input)
  {
    ret.push_back(op(value));
  }
  return ret;
}

// Compare every rank's device output against its host reference. `Equals` gives element-level
// mismatch reporting, so each host reference is staged into a pinned buffer first.
template <class T, class Op>
void check_matches(
  const std::vector<cuda::device_buffer<T>>& outputs, const std::vector<std::vector<T>>& host_inputs, Op op)
{
  REQUIRE(outputs.size() == host_inputs.size());
  for (cuda::std::size_t rank = 0; rank < outputs.size(); ++rank)
  {
    CAPTURE(rank);

    const auto& output = outputs[rank];

    REQUIRE(output.size() == host_inputs[rank].size());
    if (output.size() == 0)
    {
      continue;
    }

    const auto expected_values = reference_for_rank(host_inputs[rank], op);
    const auto expected        = cuda::make_buffer<T, cuda::mr::host_accessible>(
      output.stream(), cuda::mr::legacy_pinned_memory_resource{}, cuda::std::span<const T>{expected_values});

    output.stream().sync();
    REQUIRE_THAT(output, Equals(expected));
  }
}
} // namespace transform_test_util

#endif // CUDAX_TEST_MULTI_GPU_ALGORITHMS_TRANSFORM_TRANSFORM_COMMON_CUH
