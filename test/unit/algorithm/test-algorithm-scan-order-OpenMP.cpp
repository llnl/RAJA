//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "RAJA_test-base.hpp"

#include <array>
#include <omp.h>

namespace {

// Select the last nonzero input. Associative, with identity zero, but not
// commutative, so reversing a block prefix and a local prefix changes the result.
struct LastNonzero {
  static constexpr int identity() { return 0; }
  int operator()(int left, int right) const { return right ? right : left; }
};

}  // namespace

TEST(ScanOpenMP, Noncommutative)
{
  using ExecPolicy = RAJA::omp_parallel_for_exec;
  const std::array<int, 8> input{{1, 0, 2, 0, 0, 3, 4, 0}};
  const std::array<int, 8> inclusive_expected{{1, 1, 2, 2, 2, 3, 4, 4}};
  const std::array<int, 8> exclusive_expected{{0, 1, 1, 2, 2, 2, 3, 4}};

  const int max_threads = omp_get_max_threads();
  const int dynamic = omp_get_dynamic();
  omp_set_dynamic(0);

  for (int threads = 1; threads <= 3; ++threads) {
    SCOPED_TRACE(threads);
    omp_set_num_threads(threads);

    std::array<int, 8> output{};
    RAJA::inclusive_scan<ExecPolicy>(input, output, LastNonzero{});
    EXPECT_EQ(output, inclusive_expected);

    output = input;
    RAJA::inclusive_scan_inplace<ExecPolicy>(output, LastNonzero{});
    EXPECT_EQ(output, inclusive_expected);

    RAJA::exclusive_scan<ExecPolicy>(input, output, LastNonzero{});
    EXPECT_EQ(output, exclusive_expected);

    output = input;
    RAJA::exclusive_scan_inplace<ExecPolicy>(output, LastNonzero{});
    EXPECT_EQ(output, exclusive_expected);
  }

  omp_set_num_threads(max_threads);
  omp_set_dynamic(dynamic);
}
