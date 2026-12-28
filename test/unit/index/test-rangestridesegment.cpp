//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

///
/// Source file containing unit tests for RangeSTrideSegment
///

#include "RAJA_test-base.hpp"

#include "RAJA_unit-test-types.hpp"

#include <vector>

template<typename T>
class RangeStrideSegmentUnitTest : public ::testing::Test {};

TYPED_TEST_SUITE(RangeStrideSegmentUnitTest, UnitIndexTypes);


TYPED_TEST(RangeStrideSegmentUnitTest, Constructors)
{
    RAJA::TypedRangeStrideSegment<TypeParam> first(0, 10, 2);
    RAJA::TypedRangeStrideSegment<TypeParam> copied(first);
    ASSERT_EQ(first, copied);
    RAJA::TypedRangeStrideSegment<TypeParam> moved(std::move(first));
    ASSERT_EQ(moved, copied);
}

TYPED_TEST(RangeStrideSegmentUnitTest, Assignments)
{
    auto r = RAJA::make_strided_range<TypeParam>(static_cast<TypeParam>(0), 
                                                 static_cast<TypeParam>(5), 
                                                 static_cast<typename std::make_signed<TypeParam>::type>(3));
    RAJA::TypedRangeStrideSegment<TypeParam> seg1 = r;
    ASSERT_EQ(r, seg1);
    RAJA::TypedRangeStrideSegment<TypeParam> seg2 = std::move(r);
    ASSERT_EQ(seg2, seg1);
}

TYPED_TEST(RangeStrideSegmentUnitTest, Swaps)
{
    RAJA::TypedRangeStrideSegment<TypeParam> r1(0, 5, 2);
    RAJA::TypedRangeStrideSegment<TypeParam> r2(1, 6, 1);
    RAJA::TypedRangeStrideSegment<TypeParam> r3(r1);
    RAJA::TypedRangeStrideSegment<TypeParam> r4(r2);
    std::swap(r1, r2);
    ASSERT_EQ(r1, r4);
    ASSERT_EQ(r2, r3);
}

TYPED_TEST(RangeStrideSegmentUnitTest, Iterators)
{
    RAJA::TypedRangeStrideSegment<TypeParam> r1(0, 100, 4);
    ASSERT_EQ(TypeParam(0), *r1.begin());
    ASSERT_EQ(TypeParam(96), *(--r1.end()));
    using difftype_t = decltype(std::distance(r1.begin(), r1.end()));
    ASSERT_EQ(difftype_t(25), r1.end() - r1.begin());
    ASSERT_EQ(difftype_t(25), std::distance(r1.begin(), r1.end()));
    ASSERT_EQ(difftype_t(25), r1.size());
}

TYPED_TEST(RangeStrideSegmentUnitTest, Iteration)
{
  auto check = [](int begin, int end, int stride,
                  std::vector<TypeParam> const& expected) {
    SCOPED_TRACE(::testing::Message() << "begin=" << begin << " end=" << end
                                    << " stride=" << stride);
    RAJA::TypedRangeStrideSegment<TypeParam> segment(begin, end, stride);
    ASSERT_EQ(expected.size(), size_t(segment.size()));

    std::vector<TypeParam> actual;
    for (auto index : segment) {
      ASSERT_LT(actual.size(), expected.size());
      actual.push_back(index);
    }
    EXPECT_EQ(expected, actual);

    actual.clear();
    for (auto it = segment.begin(); it != segment.end(); ++it) {
      ASSERT_LT(actual.size(), expected.size());
      actual.push_back(*it);
    }
    EXPECT_EQ(expected, actual);

    if (!expected.empty()) {
      EXPECT_EQ(expected.back(), *(--segment.end()));
    }
  };

  check(0, 5, 2, {0, 2, 4});
  check(0, 6, 2, {0, 2, 4});
  check(0, 1, 2, {0});
  check(2, 9, 3, {2, 5, 8});
  check(2, 2, 3, {});

  if constexpr (std::is_signed<TypeParam>::value) {
    check(5, 0, -2, {5, 3, 1});
    check(5, -1, -2, {5, 3, 1});
    check(1, 0, -2, {1});
    check(9, 2, -3, {9, 6, 3});
    check(2, 2, -3, {});
    check(5, 0, 2, {});
    check(0, 5, -2, {});
  }
}

template< typename T, typename std::enable_if<std::is_unsigned<T>::value>::type* = nullptr>
void NegativeRangeStrideTestSizes()
{
}

template< typename T, typename std::enable_if<std::is_signed<T>::value>::type* = nullptr>
void NegativeRangeStrideTestSizes()
{
  RAJA::TypedRangeStrideSegment<T> segment16(-10, -2, 2);
  using difftype_t = decltype(std::distance(segment16.begin(), segment16.end()));
  ASSERT_EQ(segment16.size(), difftype_t(4));

  RAJA::TypedRangeStrideSegment<T> segment17(-5, 5, 2);
  ASSERT_EQ(segment17.size(), difftype_t(5));

  RAJA::TypedRangeStrideSegment<T> segment18(0, -5, 1);
  ASSERT_EQ(segment18.size(), difftype_t(0));
}

TYPED_TEST(RangeStrideSegmentUnitTest, Sizes)
{
  RAJA::TypedRangeStrideSegment<TypeParam> segment1(0, 20, 1);
  using difftype_t = decltype(std::distance(segment1.begin(), segment1.end()));
  ASSERT_EQ(segment1.size(), difftype_t(20));

  RAJA::TypedRangeStrideSegment<TypeParam> segment2(0, 20, 2);
  ASSERT_EQ(segment2.size(), difftype_t(10));

  RAJA::TypedRangeStrideSegment<TypeParam> segment3(0, 20, 4);
  ASSERT_EQ(segment3.size(), difftype_t(5));

  RAJA::TypedRangeStrideSegment<TypeParam> segment4(0, 20, 5);
  ASSERT_EQ(segment4.size(), difftype_t(4));

  RAJA::TypedRangeStrideSegment<TypeParam> segment5(0, 20, 10);
  ASSERT_EQ(segment5.size(), difftype_t(2));

  RAJA::TypedRangeStrideSegment<TypeParam> segment6(0, 20, 20);
  ASSERT_EQ(segment6.size(), difftype_t(1));

  // ROUNDOFFS
  RAJA::TypedRangeStrideSegment<TypeParam> segment7(0, 21, 2);
  ASSERT_EQ(segment7.size(), difftype_t(11));

  RAJA::TypedRangeStrideSegment<TypeParam> segment8(0, 21, 4);
  ASSERT_EQ(segment8.size(), difftype_t(6));

  RAJA::TypedRangeStrideSegment<TypeParam> segment9(0, 21, 5);
  ASSERT_EQ(segment9.size(), difftype_t(5));

  RAJA::TypedRangeStrideSegment<TypeParam> segment10(0, 21, 10);
  ASSERT_EQ(segment10.size(), difftype_t(3));

  RAJA::TypedRangeStrideSegment<TypeParam> segment11(0, 21, 20);
  ASSERT_EQ(segment11.size(), difftype_t(2));

  // PRIMES
  RAJA::TypedRangeStrideSegment<TypeParam> segment12(0, 7, 3);  // should produce 0,3,6
  ASSERT_EQ(segment12.size(), difftype_t(3));

  RAJA::TypedRangeStrideSegment<TypeParam> segment13(0, 13, 3);  // should produce 0,3,6,9,12
  ASSERT_EQ(segment13.size(), difftype_t(5));

  RAJA::TypedRangeStrideSegment<TypeParam> segment14(0, 17, 5);  // should produce 0,5,10,15
  ASSERT_EQ(segment14.size(), difftype_t(4));

  // NEGATIVE STRIDE
  RAJA::TypedRangeStrideSegment<TypeParam> segment15(0, 20, -2);
  ASSERT_EQ(segment15.size(), difftype_t(0));

  // NEGATIVE INDICES
  NegativeRangeStrideTestSizes<TypeParam>();
}

template <typename IDX_TYPE,
  typename std::enable_if<std::is_unsigned<RAJA::strip_index_type_t<IDX_TYPE>>::value>::type* = nullptr>
void runNegativeIndexStrideSliceTests()
{
}

template <typename IDX_TYPE, 
  typename std::enable_if<std::is_signed<RAJA::strip_index_type_t<IDX_TYPE>>::value>::type* = nullptr>
void runNegativeIndexStrideSliceTests()
{
  auto r1 = RAJA::TypedRangeStrideSegment<IDX_TYPE>(10, -1, -1);
  auto s1 = r1.slice(2, 6);

  ASSERT_EQ(IDX_TYPE(8), *s1.begin());
  ASSERT_EQ(IDX_TYPE(2), *s1.end());
  ASSERT_EQ(size_t(6), size_t(s1.size()));


  auto r2 = RAJA::TypedRangeStrideSegment<IDX_TYPE>(10, -1, -1);
  auto s2 = r2.slice(6, 6);

  ASSERT_EQ(IDX_TYPE(4), *s2.begin());
  ASSERT_EQ(IDX_TYPE(-1), *s2.end());
  ASSERT_EQ(size_t(5), size_t(s2.size()));


  auto r3 = RAJA::TypedRangeStrideSegment<IDX_TYPE>(-4, 4, 2);
  auto s3 = r3.slice(1, 2);

  ASSERT_EQ(IDX_TYPE(-2), *s3.begin());
  ASSERT_EQ(IDX_TYPE(2), *s3.end());
  ASSERT_EQ(size_t(2), size_t(s3.size()));
 
  
  auto r4 = RAJA::TypedRangeStrideSegment<IDX_TYPE>(-9, -1, 1);
  auto s4 = r4.slice(3, 6);

  ASSERT_EQ(IDX_TYPE(-6), *s4.begin());
  ASSERT_EQ(IDX_TYPE(-1), *s4.end());
  ASSERT_EQ(size_t(5), size_t(s4.size())); 
}

TYPED_TEST(RangeStrideSegmentUnitTest, Slices)
{
  auto r1 = RAJA::TypedRangeStrideSegment<TypeParam>(0, 20, 2);
  auto s1 = r1.slice(0, 5);

  ASSERT_EQ(TypeParam(0), *s1.begin());
  ASSERT_EQ(TypeParam(10), *s1.end());
  ASSERT_EQ(size_t(5), size_t(s1.size()));


  auto r2 = RAJA::TypedRangeStrideSegment<TypeParam>(0, 20, 2);
  auto s2 = r2.slice(3, 5);

  ASSERT_EQ(TypeParam(6), *s2.begin());
  ASSERT_EQ(TypeParam(16), *s2.end());
  ASSERT_EQ(size_t(5), size_t(s2.size()));


  auto r3 = RAJA::TypedRangeStrideSegment<TypeParam>(1, 19, 2);
  auto s3 = r3.slice(3, 4);

  ASSERT_EQ(TypeParam(7), *s3.begin());
  ASSERT_EQ(TypeParam(15), *s3.end());
  ASSERT_EQ(size_t(4), size_t(s3.size()));


  auto r4 = RAJA::TypedRangeStrideSegment<TypeParam>(1, 19, 2);
  auto s4 = r4.slice(5, 6);

  ASSERT_EQ(TypeParam(11), *s4.begin());
  ASSERT_EQ(TypeParam(19), *s4.end());
  ASSERT_EQ(size_t(4), size_t(s4.size()));

  runNegativeIndexStrideSliceTests<TypeParam>();
}

// Sizes and slices that only involve non-negative index values, so they must
// also hold for unsigned index types (including negative strides).
TYPED_TEST(RangeStrideSegmentUnitTest, NonNegativeIndexSizes)
{
  RAJA::TypedRangeStrideSegment<TypeParam> r1(10, 0, -1);
  using difftype_t = decltype(std::distance(r1.begin(), r1.end()));
  ASSERT_EQ(difftype_t(10), r1.size());
  ASSERT_EQ(r1.end() - r1.begin(), r1.size());

  RAJA::TypedRangeStrideSegment<TypeParam> r2(10, 0, -3);  // 10,7,4,1
  ASSERT_EQ(difftype_t(4), r2.size());
  ASSERT_EQ(r2.end() - r2.begin(), r2.size());

  RAJA::TypedRangeStrideSegment<TypeParam> r3(20, 0, -2);
  ASSERT_EQ(difftype_t(10), r3.size());

  // end not reachable from begin: empty
  RAJA::TypedRangeStrideSegment<TypeParam> r4(10, 0, 1);
  ASSERT_EQ(difftype_t(0), r4.size());
  ASSERT_EQ(r4.end() - r4.begin(), r4.size());

  RAJA::TypedRangeStrideSegment<TypeParam> r5(10, 0, 3);
  ASSERT_EQ(difftype_t(0), r5.size());
  ASSERT_EQ(r5.end() - r5.begin(), r5.size());

  RAJA::TypedRangeStrideSegment<TypeParam> r6(0, 10, -3);
  ASSERT_EQ(difftype_t(0), r6.size());
}

TYPED_TEST(RangeStrideSegmentUnitTest, NonNegativeIndexNegativeStrideSlices)
{
  auto r1 = RAJA::TypedRangeStrideSegment<TypeParam>(10, 0, -2);  // 10,8,6,4,2

  auto s1 = r1.slice(1, 2);  // 8,6
  ASSERT_EQ(TypeParam(8), *s1.begin());
  ASSERT_EQ(TypeParam(6), *(s1.begin() + 1));
  ASSERT_EQ(size_t(2), size_t(s1.size()));

  auto s2 = r1.slice(3, 10);  // 4,2
  ASSERT_EQ(TypeParam(4), *s2.begin());
  ASSERT_EQ(TypeParam(2), *(s2.begin() + 1));
  ASSERT_EQ(size_t(2), size_t(s2.size()));

  auto r2 = RAJA::TypedRangeStrideSegment<TypeParam>(9, 0, -1);  // 9,...,1
  auto s3 = r2.slice(4, 3);  // 5,4,3
  ASSERT_EQ(TypeParam(5), *s3.begin());
  ASSERT_EQ(TypeParam(3), *(s3.begin() + 2));
  ASSERT_EQ(size_t(3), size_t(s3.size()));
}

TYPED_TEST(RangeStrideSegmentUnitTest, NonNegativeIndexNegativeStrideIterators)
{
  auto r1 = RAJA::TypedRangeStrideSegment<TypeParam>(10, 0, -1);  // 10,...,1
  auto b  = r1.begin();
  auto e  = r1.end();

  ASSERT_TRUE(b < e);
  ASSERT_TRUE(b <= e);
  ASSERT_FALSE(b > e);
  ASSERT_FALSE(b >= e);
  ASSERT_TRUE((b + 3) > b);
  ASSERT_TRUE((b + 3) < e);
  ASSERT_TRUE(b != e);
  ASSERT_TRUE((b + 10) == e);

  std::vector<TypeParam> visited;
  for (auto i : r1)
  {
    ASSERT_LT(visited.size(), size_t(10));
    visited.push_back(i);
  }
  ASSERT_EQ(size_t(10), visited.size());
  ASSERT_EQ(TypeParam(10), visited.front());
  ASSERT_EQ(TypeParam(1), visited.back());

  // RAJA::Span over strided iterators (as used by RAJA::kernel tiling)
  using diff_t = typename decltype(b)::difference_type;
  auto span   = RAJA::Span<decltype(b), diff_t>(b, e);
  auto tile = span.slice(2, 2);  // 8,7
  ASSERT_EQ(TypeParam(8), *tile.begin());
  ASSERT_EQ(2, tile.end() - tile.begin());
}

TYPED_TEST(RangeStrideSegmentUnitTest, Equality)
{
  auto r1 = RAJA::TypedRangeStrideSegment<TypeParam>(0, 10, 1);
  auto r2 = RAJA::TypedRangeStrideSegment<TypeParam>(0, 10, 1);

  ASSERT_EQ(r1, r2);

  auto r3 = RAJA::TypedRangeStrideSegment<TypeParam>(1, 10, 1);

  ASSERT_TRUE( !(r1 == r3));
}
