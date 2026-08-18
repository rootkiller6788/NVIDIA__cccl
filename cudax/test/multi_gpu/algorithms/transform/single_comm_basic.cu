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
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/span>

#include <cuda/experimental/__multi_gpu/algorithm/transform/transform.h>

#include <string>
#include <vector>

#include <algorithm_common.h>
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

// Drive the transform through the single-communicator overload, one rank at a time. Unlike `sort`
// or `reduce`, `transform` never posts a collective: it only launches a rank-local kernel on the
// communicator's device. So a serial loop is correct here, and it is also the check that this
// overload really does not need every rank to participate at the same time.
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

  for (cuda::std::size_t rank = 0; rank < comms.size(); ++rank)
  {
    cudax::transform(
      cudax::distributed,
      comms[rank],
      environments[rank],
      inputs[rank].begin(),
      inputs[rank].size(),
      outputs[rank].begin(),
      op);
  }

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

MULTI_GPU_TEST("transform single-comm documentation example", c2h::type_list<int>)
{
  auto comms = this->communicators();

  if (comms.size() < 2)
  {
    SKIP("The transform documentation example requires at least two local GPUs");
  }

  auto streams_owned = nccl_test_util::make_streams();
  auto streams       = std::vector<cuda::stream_ref>{streams_owned.begin(), streams_owned.end()};

  // Must be pre-allocated since it is written to by threads
  std::vector<std::string> failed(comms.front().size());

  // `transform` is rank-local, but running every rank concurrently shows that the overload takes
  // no communicator-wide lock and needs no peer to make progress.
  run_threaded(comms.size(), [&](cuda::std::size_t i) {
    auto& communicator = comms[i];
    auto environment   = streams[i];

    REQUIRE_CUDART(cudaSetDevice(communicator.logical_device().underlying_device().get()));

    //! [transform_single_range]
    // Rank r holds the two values {2 * r, 2 * r + 1} and negates them into its own output range.
    const auto rank   = communicator.rank();
    const auto device = communicator.logical_device().underlying_device();

    auto input  = cuda::make_device_buffer<int>(environment, device, {2 * rank, 2 * rank + 1});
    auto output = cuda::make_device_buffer<int>(environment, device, input.size(), cuda::no_init);

    cudax::transform(
      cudax::distributed, communicator, environment, input.begin(), input.size(), output.begin(), cuda::std::negate<>{});

    // The operator is applied element by element, so rank r ends up with its own two values
    // negated. No other rank contributes to the result.
    const auto expected =
      cuda::make_buffer<int>(environment, cuda::mr::legacy_pinned_memory_resource{}, {-2 * rank, -(2 * rank + 1)});
    //! [transform_single_range]

    environment.sync();

    // catch2 isn't thread safe by default, so we can't use the usual requires expression. So
    // we roll a hacky version of it ourselves
    if (const auto matcher = Equals(expected); !matcher.match(output))
    {
      failed[rank] = matcher.describe();
    }
  });

  for (cuda::std::size_t i = 0; i < failed.size(); ++i)
  {
    if (const auto& err_str = failed[i]; !err_str.empty())
    {
      INFO("rank: " << i);
      REQUIRE(err_str == ""); // Should print the full error string
    }
  }
}

MULTI_GPU_TEST("transform single-comm, random inputs", transform_types)
{
  using T = typename c2h::get<0, TestType>;

  auto comms = this->communicators();
  auto rng   = transform_test_util::make_rng(C2H_SEED(2));

  std::vector<std::vector<T>> input(comms.size());
  for (auto& local : input)
  {
    transform_test_util::fill_random(local, 10'000, rng);
  }

  check_transform_case(comms, input, double_it{});
}

MULTI_GPU_TEST("transform single-comm, uneven rank sizes", transform_types)
{
  using T = typename c2h::get<0, TestType>;

  auto comms = this->communicators();
  auto rng   = transform_test_util::make_rng(C2H_SEED(2));

  std::vector<std::vector<T>> input(comms.size());
  for (cuda::std::size_t rank = 0; rank < input.size(); ++rank)
  {
    transform_test_util::fill_random(input[rank], (rank * 100) + 1, rng);
  }

  check_transform_case(comms, input, double_it{});
}

MULTI_GPU_TEST("transform single-comm, inputs with some empty ranks", transform_types)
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

MULTI_GPU_TEST("transform single-comm, all ranks empty", transform_types)
{
  using T = typename c2h::get<0, TestType>;

  auto comms = this->communicators();
  std::vector<std::vector<T>> input(comms.size());

  check_transform_case(comms, input, double_it{});
}

MULTI_GPU_TEST("transform single-comm, one item per rank", transform_types)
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

MULTI_GPU_TEST("transform single-comm, alternate operator", )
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

// The single-communicator overload wraps each argument in a one-element `span` before it calls the
// range overload. An `env` environment must survive that wrapping just like a bare `stream_ref`.
MULTI_GPU_TEST("transform single-comm, env environment", transform_types)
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

  for (cuda::std::size_t rank = 0; rank < comms.size(); ++rank)
  {
    auto env = cuda::std::execution::env{cuda::stream_ref{streams[rank]}};

    cudax::transform(
      cudax::distributed,
      comms[rank],
      env,
      inputs[rank].begin(),
      inputs[rank].size(),
      outputs[rank].begin(),
      double_it{});
  }

  transform_test_util::check_matches(outputs, host_inputs, double_it{});
}

// In place is a legal use for the single-communicator overload too.
MULTI_GPU_TEST("transform single-comm, in place", transform_types)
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

  for (cuda::std::size_t rank = 0; rank < comms.size(); ++rank)
  {
    cudax::transform(
      cudax::distributed,
      comms[rank],
      environments[rank],
      buffers[rank].begin(),
      buffers[rank].size(),
      buffers[rank].begin(),
      double_it{});
  }

  transform_test_util::check_matches(buffers, host_inputs, double_it{});
}
