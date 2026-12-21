//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#ifndef __TEST_FORALL_ICOUNT_INDEXSET_VIEW_HPP__
#define __TEST_FORALL_ICOUNT_INDEXSET_VIEW_HPP__

#include "RAJA_test-indexset-build.hpp"

#include <cstdio>
#include <algorithm>
#include <vector>


template <typename INDEX_TYPE, typename WORKING_RES, typename EXEC_POLICY>
void ForallIcountIndexSetViewTestImpl()
{

  using RangeSegType       = RAJA::TypedRangeSegment<INDEX_TYPE>;
  using RangeStrideSegType = RAJA::TypedRangeStrideSegment<INDEX_TYPE>;
  using ListSegType        = RAJA::TypedListSegment<INDEX_TYPE>;

  using IndexSetType =
  RAJA::TypedIndexSet< RangeSegType, RangeStrideSegType, ListSegType >;

  camp::resources::Resource working_res{WORKING_RES::get_default()};

  IndexSetType iset;
  std::vector<INDEX_TYPE> is_indices;
  buildIndexSet<INDEX_TYPE, RangeSegType, RangeStrideSegType, ListSegType>(
    iset, is_indices, working_res);

  //
  // Working array length
  //
  const INDEX_TYPE N = is_indices[ is_indices.size() - 1 ] + 1;

  //
  // Allocate and initialize arrays used in testing
  //
  INDEX_TYPE* working_array;
  INDEX_TYPE* check_array;
  INDEX_TYPE* test_array;

  allocateForallTestData<INDEX_TYPE>(N,
                                     working_res,
                                     &working_array,
                                     &check_array,
                                     &test_array);

  memset( test_array, 0, sizeof(INDEX_TYPE) * RAJA::stripIndexType(N) );

  working_res.memcpy(working_array, test_array,
                     sizeof(INDEX_TYPE) * RAJA::stripIndexType(N));

  INDEX_TYPE ticount {0};
  for (size_t i = 0; i < is_indices.size(); ++i) {
    test_array[RAJA::stripIndexType(ticount++)] = is_indices[i];
  }

  using layout_type =
      RAJA::TypedLayout<INDEX_TYPE, camp::tuple<INDEX_TYPE>, 0>;
  using view_type = RAJA::View< INDEX_TYPE, layout_type >;
  view_type work_view(working_array, N);

  RAJA::forall_Icount<EXEC_POLICY>(iset,
    [=] RAJA_HOST_DEVICE(RAJA::Index_type icount, INDEX_TYPE idx) {
    work_view(
        INDEX_TYPE{static_cast<RAJA::strip_index_type_t<INDEX_TYPE>>(icount)}) =
        idx;
  });

  working_res.memcpy(check_array, working_array,
                     sizeof(INDEX_TYPE) * RAJA::stripIndexType(N));

  //
  for (INDEX_TYPE i {0}; i < N; i++) {
    ASSERT_EQ(test_array[RAJA::stripIndexType(i)],
              check_array[RAJA::stripIndexType(i)]);
  }

  deallocateForallTestData<INDEX_TYPE>(working_res,
                                       working_array,
                                       check_array,
                                       test_array);
}


TYPED_TEST_SUITE_P(ForallIcountIndexSetViewTest);
template <typename T>
class ForallIcountIndexSetViewTest : public ::testing::Test
{
};

TYPED_TEST_P(ForallIcountIndexSetViewTest, IndexSetForallIcountView)
{
  using INDEX_TYPE       = typename camp::at<TypeParam, camp::num<0>>::type;
  using WORKING_RESOURCE = typename camp::at<TypeParam, camp::num<1>>::type;
  using EXEC_POLICY      = typename camp::at<TypeParam, camp::num<2>>::type;

  ForallIcountIndexSetViewTestImpl<INDEX_TYPE, WORKING_RESOURCE, EXEC_POLICY>();
}

REGISTER_TYPED_TEST_SUITE_P(ForallIcountIndexSetViewTest,
                            IndexSetForallIcountView);

#endif  // __TEST_FORALL_ICOUNT_INDEXSET_VIEW_HPP__
