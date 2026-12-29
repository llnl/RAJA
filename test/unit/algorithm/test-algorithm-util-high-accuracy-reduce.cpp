//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

///
/// Source file containing unit tests for high_accuracy_reduce and
/// HighAccuracyReduce
///

#include "RAJA_test-base.hpp"

#include <type_traits>
#include <vector>

// Floating point plus is not associative, so HighAccuracyReduce should use
// the binary tree algorithm for it.
TEST(HighAccuracyReduceUnitTest, FloatingPointPlusUsesBinaryTree)
{
  using float_plus  = RAJA::operators::plus<float>;
  using double_plus = RAJA::operators::plus<double>;

  EXPECT_TRUE((std::is_same<RAJA::HighAccuracyReduce<float, float_plus>,
                            RAJA::BinaryTreeReduce<float, float_plus>>::value));
  EXPECT_TRUE(
      (std::is_same<RAJA::HighAccuracyReduce<double, double_plus>,
                    RAJA::BinaryTreeReduce<double, double_plus>>::value));
}

// Integer operations are exact, so HighAccuracyReduce can use a left fold.
TEST(HighAccuracyReduceUnitTest, IntegerPlusUsesLeftFold)
{
  using int_plus = RAJA::operators::plus<int>;

  EXPECT_TRUE((std::is_same<RAJA::HighAccuracyReduce<int, int_plus>,
                            RAJA::LeftFoldReduce<int, int_plus>>::value));
}

TEST(HighAccuracyReduceUnitTest, FloatSumKeepsSmallValues)
{
  // the spacing of floats near 1e8 is 8, so a left fold that adds 1.0f to
  // 1e8f one at a time loses every 1.0f, while a binary tree sums the 1.0fs
  // together before adding them to 1e8f
  std::vector<float> values(1024, 1.0f);
  values.insert(values.begin(), 1.0e8f);

  float const expected = 1.0e8f + 1024.0f;
  // a binary tree still rounds a few partial sums, a left fold loses all 1024
  float const tolerance = 16.0f;

  EXPECT_NEAR(expected, RAJA::high_accuracy_reduce(values), tolerance);

  RAJA::HighAccuracyReduce<float, RAJA::operators::plus<float>> reducer;
  for (float value : values)
  {
    reducer.combine(value);
  }
  EXPECT_NEAR(expected, reducer.get(), tolerance);
}
