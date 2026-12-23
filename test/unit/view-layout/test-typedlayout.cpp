//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "RAJA_test-base.hpp"
#include "RAJA_unit-test-types.hpp"

template<typename T>
class TypedLayoutUnitTest : public ::testing::Test {};

TYPED_TEST_SUITE(TypedLayoutUnitTest, UnitIndexTypes);


TYPED_TEST(TypedLayoutUnitTest, TypedLayoutConstructors)
{

  const RAJA::TypedLayout<TypeParam, RAJA::tuple<TypeParam, TypeParam>> l(10,5);

  ASSERT_EQ(TypeParam{0}, l(TypeParam{0}, TypeParam{0}));

  ASSERT_EQ(TypeParam{2}, l(TypeParam{0}, TypeParam{2}));

  ASSERT_EQ(TypeParam{10}, l(TypeParam{2}, TypeParam{0}));

  TypeParam x{5};
  TypeParam y{0};
  l.toIndices(TypeParam{10}, y, x);
  ASSERT_EQ(x, TypeParam{0});
  ASSERT_EQ(y, TypeParam{2});
}

TYPED_TEST(TypedLayoutUnitTest, 2D_accessor)
{
  using my_layout = RAJA::TypedLayout<TypeParam, RAJA::tuple<TypeParam, TypeParam>>;

  /*
   * Construct a 2D layout:
   *
   * I is stride 5
   * J is stride 1
   *
   * Linear indices range from [0, 15)
   *
   */

  // Construct using variadic "sizes" ctor
  const my_layout layout_a(3, 5);

  // Construct using copy ctor
  const my_layout layout_b(layout_a);

  // Test default ctor and assignment operator
  my_layout layout;
  layout = layout_b;


  ASSERT_EQ(TypeParam(0), layout(0, 0));

  ASSERT_EQ(TypeParam(5), layout(1, 0));
  ASSERT_EQ(TypeParam(14), layout(2, 4));

  ASSERT_EQ(TypeParam(1), layout(0, 1));
  ASSERT_EQ(TypeParam(4), layout(0, 4));

  // Check that we get the identity
  for (int k = 0; k < 15; ++k) {

    // inverse map
    TypeParam i, j;
    layout.toIndices(k, i, j);

    // forward map
    TypeParam k2 = layout(i, j);

    // check ident
    ASSERT_EQ(k, k2);

    // check with a and b
    ASSERT_EQ(k2, layout_a(i, j));
    ASSERT_EQ(k2, layout_b(i, j));
  }

}

TYPED_TEST(TypedLayoutUnitTest, 2D_IJ_ProjJ)
{
  using my_layout = RAJA::TypedLayout<TypeParam, RAJA::tuple<TypeParam, TypeParam>>;

  /*
   * Construct a 2D projective layout:
   *
   * I is stride 1
   * J is stride 0  -  projected out
   *
   * Linear indices range from [0, 7)
   *
   * values of J should have no effect on linear index
   *
   * All linear indices should produce J=0
   *
   */

  // Construct using variadic "sizes" ctor
  // Zero for J size should correctly produce projective layout
  const my_layout layout(7, 0);

  ASSERT_EQ(TypeParam(0), layout(0, 0));

  ASSERT_EQ(TypeParam(1), layout(1, 0));
  ASSERT_EQ(TypeParam(3), layout(3, 0));

  // J should be projected out
  ASSERT_EQ(TypeParam(0), layout(0, 1));
  ASSERT_EQ(TypeParam(0), layout(0, 5));

  TypeParam pK {0};
  // Check that we get the identity (mod 7)
  for (int k = 0; k < 20; ++k) {

    // inverse map
    TypeParam i, j;
    layout.toIndices(pK, i, j);

    // forward map
    TypeParam k2 = layout(i, j);

    // check ident
    ASSERT_EQ(pK % 7, k2);

    // check projection of j
    ASSERT_EQ(j, TypeParam(0));
    pK++;
  }
}

TYPED_TEST(TypedLayoutUnitTest, 2D_StaticLayout)
{
  RAJA::Layout<2, TypeParam> dynamic_layout(7, 5);
  using static_layout = RAJA::TypedStaticLayout<RAJA::PERM_IJ,TypeParam,RAJA::list<TypeParam,TypeParam>,7,5>;

  // Check that we get the same layout
  for (TypeParam i {0}; i < 7; ++i) {
    for (TypeParam j {0}; j < 5; ++j) {

      ASSERT_EQ(dynamic_layout(i, j), static_layout::s_oper(i,j));
    }
  }

}

TYPED_TEST(TypedLayoutUnitTest, 2D_PermutedStaticLayout)
{
  auto dynamic_layout =
    RAJA::make_permuted_layout({{7, 5}},
                               RAJA::as_array<RAJA::PERM_JI>::get());
  using static_layout = RAJA::TypedStaticLayout<RAJA::PERM_JI,
                                                TypeParam,
                                                RAJA::list<TypeParam,TypeParam>, 7,5>;

  // Check that we get the same layout
  for (TypeParam i {0}; i < 7; ++i) {
    for (TypeParam j {0}; j < 5; ++j) {
      ASSERT_EQ(TypeParam(dynamic_layout(i, j)), static_layout::s_oper(i,j));
    }
  }
}

TYPED_TEST(TypedLayoutUnitTest, 3D_PermutedStaticLayout)
{
  auto dynamic_layout =
    RAJA::make_permuted_layout({{7, 13, 5}},
                               RAJA::as_array<RAJA::PERM_JKI>::get());
  using static_layout = RAJA::TypedStaticLayout<RAJA::PERM_JKI,
                                                TypeParam,
                                                RAJA::list<TypeParam,TypeParam,TypeParam>,
                                                7,13,5>;

  // Check that we get the same layout
  for (TypeParam i {0}; i < 7; ++i) {
    for (TypeParam j {0}; j < 9; ++j) {
      for (TypeParam k {0}; k < 5; ++k) {
        ASSERT_EQ(TypeParam(dynamic_layout(i, j, k)), static_layout::s_oper(i,j,k));
      }
    }
  }
}


TYPED_TEST(TypedLayoutUnitTest, 4D_PermutedStaticLayout)
{
  auto dynamic_layout =
    RAJA::make_permuted_layout({{7, 13, 5, 17}},
                               RAJA::as_array<RAJA::PERM_LJKI>::get());
  using static_layout = RAJA::TypedStaticLayout<RAJA::PERM_LJKI,
                                                TypeParam,
                                                RAJA::list<TypeParam,TypeParam,TypeParam,TypeParam>,
                                                7,13,5,17>;

  // Check that we get the same layout
  for (TypeParam i {0}; i < 7; ++i) {
    for (TypeParam j {0}; j < 8; ++j) {
      for (TypeParam k {0}; k < 5; ++k) {
        for (TypeParam l {0}; l < 5; ++l) {
          ASSERT_EQ(TypeParam(dynamic_layout(i, j, k, l)), static_layout::s_oper(i,j,k,l));
        }
      }
    }
  }
}

RAJA_INDEX_VALUE_T(UniformLayoutIndex, int, "UniformLayoutIndex");

TEST(UniformStrongLayout, MappingAndInverse)
{
  using I = UniformLayoutIndex;
  RAJA::Layout<3, I> layout(3, 4, 5);
  static_assert(std::is_same<decltype(layout(I(0), I(0), I(0))), I>::value,
                "The linear result must retain the strong type");
  EXPECT_EQ(60, layout.size());
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 4; ++j) {
      for (int k = 0; k < 5; ++k) {
        I linear = layout(I(i), I(j), I(k));
        EXPECT_EQ(i * 20 + j * 5 + k, RAJA::stripIndexType(linear));
        I x, y, z;
        layout.toIndices(linear, x, y, z);
        EXPECT_EQ(I(i), x);
        EXPECT_EQ(I(j), y);
        EXPECT_EQ(I(k), z);
      }
    }
  }
}

TEST(UniformStrongLayout, StrideOneAndProjection)
{
  using I = UniformLayoutIndex;
  RAJA::Layout<2, I> layout(3, 5);
  RAJA::Layout<2, I, 1> stride_one(layout);
  EXPECT_EQ(I(14), stride_one(I(2), I(4)));
  EXPECT_EQ(1, stride_one.stride_one_dim);

  RAJA::Layout<3, I> projected(7, 0, 5);
  EXPECT_EQ(I(34), projected(I(6), I(8), I(4)));
  I x, y, z;
  projected.toIndices(I(34), x, y, z);
  EXPECT_EQ(I(6), x);
  EXPECT_EQ(I(0), y);
  EXPECT_EQ(I(4), z);
}

TEST(UniformStrongLayout, PermutedLayoutAndShiftedView)
{
  using I = UniformLayoutIndex;
  auto permuted = RAJA::make_permuted_layout(std::array<RAJA::idx_t, 2>{{3, 5}},
                                            std::array<RAJA::idx_t, 2>{{1, 0}});
  RAJA::Layout<2, I> layout(permuted);
  EXPECT_EQ(I(13), layout(I(1), I(4)));
  int data[15] = {};
  RAJA::View<int, RAJA::Layout<2, I>> view(data, layout);
  view(I(1), I(4)) = 42;
  EXPECT_EQ(42, data[13]);
  auto shifted = view.shift(std::array<int, 2>{{-2, 3}});
  EXPECT_EQ(42, shifted(I(-1), I(7)));

  RAJA::TypedView<int, RAJA::Layout<2, I>, I, I> typed_view(data, layout);
  EXPECT_EQ(42, typed_view(I(1), I(4)));
  auto shifted_typed = typed_view.shift(std::array<int, 2>{{-2, 3}});
  EXPECT_EQ(42, shifted_typed(I(-1), I(7)));

  int line[5] = {0, 42, 0, 0, 0};
  RAJA::Layout<1> one_layout(5);
  RAJA::View<int, RAJA::Layout<1, I, 0>> one_view(line, one_layout);
  EXPECT_EQ(42, one_view(I(1)));
  RAJA::TypedView<int, RAJA::Layout<1, I>, I> one_dimensional(line, 5);
  auto shifted_one = one_dimensional.shift(std::array<int, 1>{{2}});
  EXPECT_EQ(42, shifted_one[I(3)]);

  RAJA::View<int, RAJA::OffsetLayout<1, I>> old_offset_view(
      line, RAJA::make_offset_layout<1, I>({{I(2)}}, {{I(7)}}));
  EXPECT_EQ(42, old_offset_view(I(3)));
}
