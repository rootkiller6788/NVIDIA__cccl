//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/std/array>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/ranges>
#include <cuda/std/span>

#include <cuda/experimental/__multi_gpu/algorithm/transform/transform.h>

#include <vector>

#include <nccl_test_common.h>
#include <testing.cuh>

#include "transform_common.cuh"
#include <c2h/catch2_test_helper.h>

namespace
{
using transform_test_util::double_it;
using transform_test_util::make_value;
using transform_test_util::negate_it;
using transform_test_util::transform_types;

// Takes an `int32_t` and returns a `double`, so the input and the output value types differ.
struct halve_to_double
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr double operator()(const cuda::std::int32_t& value) const
  {
    return static_cast<double>(value) / 2.0;
  }
};

// Run the whole world's transform through the range overload and check every rank against its own
// host reference. `transform` is rank-local, so a rank must only see its own input.
template <class T, class Op>
void check_transform_case(
  cuda::std::span<cudax::nccl_communicator_ref> comms, const std::vector<std::vector<T>>& host_inputs, Op op)
{
  REQUIRE(host_inputs.size() == comms.size());

  auto streams      = nccl_test_util::make_streams();
  auto environments = std::vector<cuda::stream_ref>{streams.begin(), streams.end()};
  auto inputs       = transform_test_util::make_device_inputs(comms, environments, host_inputs);
  auto outputs      = transform_test_util::make_device_outputs(comms, environments, host_inputs);

  const auto inputs_copy = inputs;

  cudax::transform(
    cudax::distributed,
    comms,
    environments,
    inputs | cuda::std::views::transform(cuda::std::ranges::begin),
    inputs | cuda::std::views::transform(cuda::std::ranges::size),
    outputs | cuda::std::views::transform(cuda::std::ranges::begin),
    op);

  // `transform` writes only to the output range, so the input must come back unchanged.
  REQUIRE(inputs.size() == inputs_copy.size());
  for (cuda::std::size_t rank = 0; rank < inputs.size(); ++rank)
  {
    CAPTURE(rank);
    inputs[rank].stream().sync();
    REQUIRE_THAT(inputs[rank], Equals(inputs_copy[rank]));
  }

  transform_test_util::check_matches(outputs, host_inputs, op);
}
} // namespace

MULTI_GPU_TEST("transform documentation example", c2h::type_list<int>)
{
  auto comms = this->communicators();

  if (comms.size() != 2)
  {
    SKIP("The transform documentation example requires exactly two local GPUs");
  }

  auto streams_owned = nccl_test_util::make_streams();
  // Convert to stream_ref directly, cuda::stream on their own cant be passed directly to CUB
  auto streams = std::vector<cuda::stream_ref>{streams_owned.begin(), streams_owned.end()};

  //! [transform]
  // Rank 0 holds {1, 2} and rank 1 holds {3, 4}. Each rank transforms only the elements it owns.
  constexpr cuda::std::array input_values_0{1, 2};
  constexpr cuda::std::array input_values_1{3, 4};

  std::vector<cuda::device_buffer<int>> inputs;
  std::vector<cuda::device_buffer<int>> outputs;

  for (cuda::std::size_t i = 0; i < comms.size(); ++i)
  {
    const auto device = comms[i].logical_device().underlying_device();

    inputs.emplace_back(i == 0 ? cuda::make_device_buffer<int>(streams[i], device, input_values_0)
                               : cuda::make_device_buffer<int>(streams[i], device, input_values_1));
    outputs.emplace_back(cuda::make_device_buffer<int>(streams[i], device, inputs[i].size(), cuda::no_init));
  }

  cudax::transform(
    cudax::distributed,
    comms,
    // Passing streams as the environment directly
    streams,
    inputs | cuda::std::views::transform(cuda::std::ranges::begin),
    inputs | cuda::std::views::transform(cuda::std::ranges::size),
    outputs | cuda::std::views::transform(cuda::std::ranges::begin),
    cuda::std::negate<>{});

  // The operator is applied element by element, in place of the input element.
  constexpr cuda::std::array expected_rank_0{-1, -2};
  constexpr cuda::std::array expected_rank_1{-3, -4};
  const auto expected_0 =
    cuda::make_buffer<int>(outputs[0].stream(), cuda::mr::legacy_pinned_memory_resource{}, expected_rank_0);
  const auto expected_1 =
    cuda::make_buffer<int>(outputs[1].stream(), cuda::mr::legacy_pinned_memory_resource{}, expected_rank_1);
  //! [transform]

  for (auto& stream : streams)
  {
    stream.sync();
  }

  REQUIRE_THAT(outputs[0], Equals(expected_0));
  REQUIRE_THAT(outputs[1], Equals(expected_1));
}

MULTI_GPU_TEST("transform, random inputs", transform_types)
{
  using T = typename c2h::get<0, TestType>;

  auto comms = this->communicators();
  auto rng   = transform_test_util::make_rng(C2H_SEED(2));

  std::vector<std::vector<T>> input(comms.size());
  for (auto& local : input)
  {
    transform_test_util::fill_random(local, 100'000, rng);
  }

  check_transform_case(comms, input, double_it{});
}

MULTI_GPU_TEST("transform, uneven rank sizes", transform_types)
{
  using T = typename c2h::get<0, TestType>;

  auto comms = this->communicators();
  auto rng   = transform_test_util::make_rng(C2H_SEED(2));

  std::vector<std::vector<T>> input(comms.size());
  for (cuda::std::size_t rank = 0; rank < input.size(); ++rank)
  {
    transform_test_util::fill_random(input[rank], (rank * 1'000) + 1, rng);
  }

  check_transform_case(comms, input, double_it{});
}

MULTI_GPU_TEST("transform, inputs with some empty ranks", transform_types)
{
  using T = typename c2h::get<0, TestType>;

  auto comms = this->communicators();
  auto rng   = transform_test_util::make_rng(C2H_SEED(2));

  std::vector<std::vector<T>> input(comms.size());
  for (cuda::std::size_t rank = 1; rank < input.size(); rank += 2)
  {
    transform_test_util::fill_random(input[rank], 1'000, rng);
  }

  check_transform_case(comms, input, double_it{});
}

MULTI_GPU_TEST("transform, all ranks empty", transform_types)
{
  using T = typename c2h::get<0, TestType>;

  auto comms = this->communicators();
  std::vector<std::vector<T>> input(comms.size());

  check_transform_case(comms, input, double_it{});
}

// An empty communicator range must be a no-op. The range overload takes its rank count from the
// communicator range, so nothing may be launched and nothing may be read from the other ranges.
MULTI_GPU_TEST("transform, no communicators", transform_types)
{
  using T = typename c2h::get<0, TestType>;

  const auto comms = cuda::std::span<cudax::nccl_communicator_ref>{};
  std::vector<std::vector<T>> input(comms.size());

  check_transform_case(comms, input, double_it{});
}

MULTI_GPU_TEST("transform, one item per rank", transform_types)
{
  using T = typename c2h::get<0, TestType>;

  auto comms = this->communicators();
  std::vector<std::vector<T>> input(comms.size());

  for (cuda::std::size_t rank = 0; rank < input.size(); ++rank)
  {
    input[rank].push_back(make_value<T>(static_cast<cuda::std::int64_t>(rank) + 1));
  }

  check_transform_case(comms, input, double_it{});
}

// Only rank 0 has work. The other ranks must still get a correctly sized, untouched output.
MULTI_GPU_TEST("transform, skewed rank sizes", transform_types)
{
  using T = typename c2h::get<0, TestType>;

  auto comms = this->communicators();
  auto rng   = transform_test_util::make_rng(C2H_SEED(2));

  std::vector<std::vector<T>> input(comms.size());
  for (cuda::std::size_t rank = 0; rank < input.size(); ++rank)
  {
    transform_test_util::fill_random(input[rank], rank == 0 ? 1'000 : 1, rng);
  }

  check_transform_case(comms, input, double_it{});
}

// A second operator type, so that nothing in the dispatch path assumes the operator used by the
// other tests.
MULTI_GPU_TEST("transform, alternate operator", )
{
  auto comms = this->communicators();
  auto rng   = transform_test_util::make_rng(C2H_SEED(2));

  std::vector<std::vector<int>> input(comms.size());
  for (auto& local : input)
  {
    transform_test_util::fill_random(local, 1'000, rng);
  }

  check_transform_case(comms, input, negate_it{});
}

// The environment is an `env` carrying a stream rather than a bare `stream_ref`, which is the
// other shape `transform` must accept for the `get_stream` query.
MULTI_GPU_TEST("transform, env environments", transform_types)
{
  using T = typename c2h::get<0, TestType>;

  auto comms = this->communicators();
  auto rng   = transform_test_util::make_rng(C2H_SEED(2));

  std::vector<std::vector<T>> host_inputs(comms.size());
  for (auto& local : host_inputs)
  {
    transform_test_util::fill_random(local, 1'000, rng);
  }

  auto streams     = nccl_test_util::make_streams();
  auto stream_refs = std::vector<cuda::stream_ref>{streams.begin(), streams.end()};
  auto inputs      = transform_test_util::make_device_inputs(comms, stream_refs, host_inputs);
  auto outputs     = transform_test_util::make_device_outputs(comms, stream_refs, host_inputs);

  std::vector<decltype(cuda::std::execution::env{cuda::stream_ref{streams[0]}})> envs;

  envs.reserve(comms.size());
  for (cuda::std::size_t rank = 0; rank < comms.size(); ++rank)
  {
    envs.emplace_back(cuda::std::execution::env{cuda::stream_ref{streams[rank]}});
  }

  cudax::transform(
    cudax::distributed,
    comms,
    envs,
    inputs | cuda::std::views::transform(cuda::std::ranges::begin),
    inputs | cuda::std::views::transform(cuda::std::ranges::size),
    outputs | cuda::std::views::transform(cuda::std::ranges::begin),
    double_it{});

  transform_test_util::check_matches(outputs, host_inputs, double_it{});
}

// The output type does not have to match the input type. `transform` must use the output
// iterator's value type when it checks the operator, which is what the `__output_iter_type`
// property in `algorithm/common.h` provides.
MULTI_GPU_TEST("transform, differing input and output types", )
{
  auto comms = this->communicators();

  auto streams      = nccl_test_util::make_streams();
  auto environments = std::vector<cuda::stream_ref>{streams.begin(), streams.end()};

  constexpr cuda::std::size_t values_per_rank = 100;

  std::vector<std::vector<cuda::std::int32_t>> host_inputs(comms.size());
  for (auto& local : host_inputs)
  {
    local.resize(values_per_rank);
    for (cuda::std::size_t item = 0; item < local.size(); ++item)
    {
      local[item] = static_cast<cuda::std::int32_t>(item);
    }
  }

  auto inputs = transform_test_util::make_device_inputs(comms, environments, host_inputs);

  std::vector<cuda::device_buffer<double>> outputs;
  outputs.reserve(comms.size());
  for (cuda::std::size_t rank = 0; rank < comms.size(); ++rank)
  {
    outputs.emplace_back(cuda::make_device_buffer<double>(
      environments[rank], comms[rank].logical_device().underlying_device(), host_inputs[rank].size(), cuda::no_init));
  }

  cudax::transform(
    cudax::distributed,
    comms,
    environments,
    inputs | cuda::std::views::transform(cuda::std::ranges::begin),
    inputs | cuda::std::views::transform(cuda::std::ranges::size),
    outputs | cuda::std::views::transform(cuda::std::ranges::begin),
    halve_to_double{});

  for (cuda::std::size_t rank = 0; rank < comms.size(); ++rank)
  {
    CAPTURE(rank);

    std::vector<double> expected_values(host_inputs[rank].size());
    for (cuda::std::size_t item = 0; item < expected_values.size(); ++item)
    {
      expected_values[item] = static_cast<double>(host_inputs[rank][item]) / 2.0;
    }

    const auto expected = cuda::make_buffer<double, cuda::mr::host_accessible>(
      outputs[rank].stream(), cuda::mr::legacy_pinned_memory_resource{}, cuda::std::span<const double>{expected_values});

    outputs[rank].stream().sync();
    REQUIRE_THAT(outputs[rank], Equals(expected));
  }
}

// In-place is a legal use: the output iterator may alias the input iterator.
MULTI_GPU_TEST("transform, in place", transform_types)
{
  using T = typename c2h::get<0, TestType>;

  auto comms = this->communicators();
  auto rng   = transform_test_util::make_rng(C2H_SEED(2));

  std::vector<std::vector<T>> host_inputs(comms.size());
  for (auto& local : host_inputs)
  {
    transform_test_util::fill_random(local, 1'000, rng);
  }

  auto streams      = nccl_test_util::make_streams();
  auto environments = std::vector<cuda::stream_ref>{streams.begin(), streams.end()};
  auto buffers      = transform_test_util::make_device_inputs(comms, environments, host_inputs);

  cudax::transform(
    cudax::distributed,
    comms,
    environments,
    buffers | cuda::std::views::transform(cuda::std::ranges::begin),
    buffers | cuda::std::views::transform(cuda::std::ranges::size),
    buffers | cuda::std::views::transform(cuda::std::ranges::begin),
    double_it{});

  transform_test_util::check_matches(buffers, host_inputs, double_it{});
}
