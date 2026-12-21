//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

///
/// Source file containing tests for atomic exchange and swap methods
///

#include "RAJA/RAJA.hpp"

#include "RAJA_gtest.hpp"

#if defined(RAJA_ENABLE_CUDA)
#include "RAJA_unit-test-forone.hpp"
#endif

// Basic Exchange

template <typename T>
class AtomicRefBasicExchangeUnitTest : public ::testing::Test
{};

TYPED_TEST_SUITE_P( AtomicRefBasicExchangeUnitTest );

TYPED_TEST_P( AtomicRefBasicExchangeUnitTest, BasicExchanges )
{
  using T = typename std::tuple_element<0, TypeParam>::type;
  using AtomicPolicy = typename std::tuple_element<1, TypeParam>::type;

  T swapper = (T)91;
  T theval = (T)0;
  T * memaddr = &theval;

  // explicit constructor with memory address
  RAJA::AtomicRef<T, AtomicPolicy> test1( memaddr );

  // test exchange method
  swapper = test1.exchange( swapper );
  ASSERT_EQ( test1, (T)91 );
  ASSERT_EQ( swapper, (T)0 );

  // test CAS method
  swapper = test1.CAS( (T)91, swapper );
  ASSERT_EQ( test1, (T)0 );
  ASSERT_EQ( swapper, (T)91 );


  bool result = true;
  T testval = (T)19;
  T & valref = testval;

  // test strong exchange method
  result = test1.compare_exchange_strong( valref, testval );
  ASSERT_EQ( result, false );
  ASSERT_EQ( test1, (T)0 );
  ASSERT_EQ( swapper, (T)91 );
  ASSERT_EQ( testval, (T)0 );

  // test weak exchange method (same as strong exchange)
  result = test1.compare_exchange_weak( valref, swapper );
  ASSERT_EQ( result, true );
  ASSERT_EQ( test1, (T)91 );
  ASSERT_EQ( swapper, (T)91 );
  ASSERT_EQ( testval, (T)0 );
}

REGISTER_TYPED_TEST_SUITE_P( AtomicRefBasicExchangeUnitTest,
                             BasicExchanges
                           );

using basic_types = 
    ::testing::Types<
                      std::tuple<int, RAJA::builtin_atomic>,
                      std::tuple<int, RAJA::seq_atomic>,
                      std::tuple<unsigned int, RAJA::builtin_atomic>,
                      std::tuple<unsigned int, RAJA::seq_atomic>,
                      std::tuple<unsigned long long int, RAJA::builtin_atomic>,
                      std::tuple<unsigned long long int, RAJA::seq_atomic>,
                      std::tuple<float, RAJA::builtin_atomic>,
                      std::tuple<float, RAJA::seq_atomic>,
                      std::tuple<double, RAJA::builtin_atomic>,
                      std::tuple<double, RAJA::seq_atomic>
#if defined(RAJA_ENABLE_OPENMP)
                      ,
                      std::tuple<int, RAJA::omp_atomic>,
                      std::tuple<unsigned int, RAJA::omp_atomic>,
                      std::tuple<unsigned long long int, RAJA::omp_atomic>,
                      std::tuple<float, RAJA::omp_atomic>,
                      std::tuple<double, RAJA::omp_atomic>
#endif
#if defined(RAJA_ENABLE_CUDA)
                      ,
                      std::tuple<int, RAJA::auto_atomic>,
                      std::tuple<int, RAJA::cuda_atomic>,
                      std::tuple<unsigned int, RAJA::auto_atomic>,
                      std::tuple<unsigned int, RAJA::cuda_atomic>,
                      std::tuple<unsigned long long int, RAJA::auto_atomic>,
                      std::tuple<unsigned long long int, RAJA::cuda_atomic>,
                      std::tuple<float, RAJA::auto_atomic>,
                      std::tuple<float, RAJA::cuda_atomic>
#endif
                    >;

INSTANTIATE_TYPED_TEST_SUITE_P( BasicExchangeUnitTest,
                                AtomicRefBasicExchangeUnitTest,
                                basic_types
                              );


// Pure CUDA test.
#if defined(RAJA_ENABLE_CUDA)
// CUDA Accessors

template <typename T>
class AtomicRefCUDAExchangeUnitTest : public ::testing::Test
{};

TYPED_TEST_SUITE_P( AtomicRefCUDAExchangeUnitTest );

GPU_TYPED_TEST_P( AtomicRefCUDAExchangeUnitTest, CUDAExchanges )
{
  using T = typename std::tuple_element<0, TypeParam>::type;
  using AtomicPolicy = typename std::tuple_element<1, TypeParam>::type;

  T * swapper = nullptr;
  T * memaddr = nullptr;
  T * testval = nullptr;
  bool * result = nullptr;
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaMallocManaged, &swapper, sizeof(T));
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaMallocManaged, &memaddr, sizeof(T));
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaMallocManaged, &testval, sizeof(T));
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaMallocManaged, &result, sizeof(bool));
  swapper[0] = (T)91;
  memaddr[0] = (T)0;
  testval[0] = (T)19;
  result[0] = true;
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaDeviceSynchronize);

  // explicit constructor with memory address
  RAJA::AtomicRef<T, AtomicPolicy> test1( memaddr );

  // test exchange method
  forone<test_cuda>( [=] __device__ () {swapper[0] = test1.exchange( swapper[0] );} );
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaDeviceSynchronize);
  ASSERT_EQ( test1, (T)91 );
  ASSERT_EQ( swapper[0], (T)0 );

  // test CAS method
  forone<test_cuda>( [=] __device__ () {swapper[0] = test1.CAS( (T)91, swapper[0] );} );
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaDeviceSynchronize);
  ASSERT_EQ( test1, (T)0 );
  ASSERT_EQ( swapper[0], (T)91 );

  // test strong exchange method
  forone<test_cuda>( [=] __device__ () {result[0] = test1.compare_exchange_strong( testval[0], testval[0] );} );
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaDeviceSynchronize);
  ASSERT_EQ( result[0], false );
  ASSERT_EQ( test1, (T)0 );
  ASSERT_EQ( swapper[0], (T)91 );
  ASSERT_EQ( testval[0], (T)0 );

  // test weak exchange method (same as strong exchange)
  forone<test_cuda>( [=] __device__ () {result[0] = test1.compare_exchange_weak( testval[0], swapper[0] );} );
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaDeviceSynchronize);
  ASSERT_EQ( result[0], true );
  ASSERT_EQ( test1, (T)91 );
  ASSERT_EQ( swapper[0], (T)91 );
  ASSERT_EQ( testval[0], (T)0 );

  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaDeviceSynchronize);
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaFree, swapper);
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaFree, memaddr);
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaFree, testval);
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaFree, result);
}

REGISTER_TYPED_TEST_SUITE_P( AtomicRefCUDAExchangeUnitTest,
                             CUDAExchanges
                           );

using CUDA_types = 
    ::testing::Types<
                      std::tuple<int, RAJA::auto_atomic>,
                      std::tuple<int, RAJA::cuda_atomic>,
                      std::tuple<unsigned int, RAJA::auto_atomic>,
                      std::tuple<unsigned int, RAJA::cuda_atomic>,
                      std::tuple<unsigned long long int, RAJA::auto_atomic>,
                      std::tuple<unsigned long long int, RAJA::cuda_atomic>,
                      std::tuple<float, RAJA::auto_atomic>,
                      std::tuple<float, RAJA::cuda_atomic>,
                      std::tuple<double, RAJA::auto_atomic>,
                      std::tuple<double, RAJA::cuda_atomic>
                    >;

INSTANTIATE_TYPED_TEST_SUITE_P( CUDAExchangeUnitTest,
                                AtomicRefCUDAExchangeUnitTest,
                                CUDA_types
                              );

struct ExchangeStruct64 { unsigned long long value; };

enum class ExchangeEnum32 : int { old_value = -17, new_value = 29 };
enum class ExchangeEnum64 : long long { old_value = -17, new_value = 29 };

GPU_TEST(AtomicExchangeCUDA, UserDefinedStruct)
{
  ExchangeStruct64* custom = nullptr;
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaMallocManaged, &custom, 2 * sizeof(*custom));

  custom[0] = ExchangeStruct64 {17};
  forone<test_cuda>([=] __device__ () {
    custom[1] = RAJA::atomicExchange<RAJA::cuda_atomic>(
        &custom[0], ExchangeStruct64 {29});
  });
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaDeviceSynchronize);

  ASSERT_EQ(custom[0].value, 29ULL);
  ASSERT_EQ(custom[1].value, 17ULL);

  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaFree, custom);
}

GPU_TEST(AtomicExchangeCUDA, CompareAndGenericStruct)
{
  ExchangeStruct64* custom = nullptr;
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaMallocManaged, &custom, 4 * sizeof(*custom));

  custom[0] = ExchangeStruct64 {17};
  forone<test_cuda>([=] __device__ () {
    custom[1] = RAJA::atomicCAS<RAJA::cuda_atomic>(
        &custom[0], ExchangeStruct64 {19}, ExchangeStruct64 {29});
    custom[2] = RAJA::atomicCAS<RAJA::cuda_atomic>(
        &custom[0], ExchangeStruct64 {17}, ExchangeStruct64 {29});
    custom[3] = RAJA::atomicGeneric<RAJA::cuda_atomic>(
        &custom[0], [] __device__ (ExchangeStruct64 old) {
          return ExchangeStruct64 {old.value + 5};
        });
  });
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaDeviceSynchronize);

  ASSERT_EQ(custom[0].value, 34ULL);
  ASSERT_EQ(custom[1].value, 17ULL);
  ASSERT_EQ(custom[2].value, 17ULL);
  ASSERT_EQ(custom[3].value, 29ULL);

  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaFree, custom);
}

GPU_TEST(AtomicExchangeCUDA, EnumTypes)
{
  ExchangeEnum32* enum32 = nullptr;
  ExchangeEnum64* enum64 = nullptr;
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaMallocManaged, &enum32, 2 * sizeof(*enum32));
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaMallocManaged, &enum64, 2 * sizeof(*enum64));

  enum32[0] = ExchangeEnum32::old_value;
  enum64[0] = ExchangeEnum64::old_value;
  forone<test_cuda>([=] __device__ () {
    enum32[1] = RAJA::atomicExchange<RAJA::cuda_atomic>(
        &enum32[0], ExchangeEnum32::new_value);
    enum64[1] = RAJA::atomicExchange<RAJA::cuda_atomic>(
        &enum64[0], ExchangeEnum64::new_value);
  });
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaDeviceSynchronize);

  ASSERT_EQ(enum32[0], ExchangeEnum32::new_value);
  ASSERT_EQ(enum32[1], ExchangeEnum32::old_value);
  ASSERT_EQ(enum64[0], ExchangeEnum64::new_value);
  ASSERT_EQ(enum64[1], ExchangeEnum64::old_value);

  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaFree, enum32);
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaFree, enum64);
}

GPU_TEST(AtomicExchangeCUDA, CompareAndGenericEnum)
{
  ExchangeEnum32* value = nullptr;
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaMallocManaged, &value, 3 * sizeof(*value));

  value[0] = ExchangeEnum32::old_value;
  forone<test_cuda>([=] __device__ () {
    value[1] = RAJA::atomicCAS<RAJA::cuda_atomic>(
        &value[0], ExchangeEnum32::old_value, ExchangeEnum32::new_value);
    value[2] = RAJA::atomicGeneric<RAJA::cuda_atomic>(
        &value[0], [] __device__ (ExchangeEnum32) {
          return ExchangeEnum32::old_value;
        });
  });
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaDeviceSynchronize);

  ASSERT_EQ(value[0], ExchangeEnum32::old_value);
  ASSERT_EQ(value[1], ExchangeEnum32::old_value);
  ASSERT_EQ(value[2], ExchangeEnum32::new_value);

  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaFree, value);
}

GPU_TEST(AtomicExchangeCUDA, CompareAndGenericShort)
{
  unsigned short* value = nullptr;
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaMallocManaged, &value, 3 * sizeof(*value));

  value[0] = 17;
  forone<test_cuda>([=] __device__ () {
    value[1] = RAJA::atomicCAS<RAJA::cuda_atomic>(
        &value[0], static_cast<unsigned short>(17),
        static_cast<unsigned short>(29));
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12090
    value[2] = RAJA::atomicGeneric<RAJA::cuda_atomic>(
        &value[0], [] __device__ (unsigned short old) {
          return static_cast<unsigned short>(old + 5);
        });
#endif
  });
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaDeviceSynchronize);

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12090
  ASSERT_EQ(value[0], 34);
  ASSERT_EQ(value[2], 29);
#else
  ASSERT_EQ(value[0], 29);
#endif
  ASSERT_EQ(value[1], 17);

  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaFree, value);
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12090
GPU_TEST(AtomicExchangeCUDA, SmallIntegralTypes)
{
  unsigned char* byte_value = nullptr;
  unsigned short* short_value = nullptr;
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaMallocManaged, &byte_value,
                                 2 * sizeof(*byte_value));
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaMallocManaged, &short_value,
                                 2 * sizeof(*short_value));

  byte_value[0] = 17;
  short_value[0] = 19;
  forone<test_cuda>([=] __device__ () {
    byte_value[1] = RAJA::atomicExchange<RAJA::cuda_atomic>(
        &byte_value[0], static_cast<unsigned char>(29));
    short_value[1] = RAJA::atomicExchange<RAJA::cuda_atomic>(
        &short_value[0], static_cast<unsigned short>(31));
  });
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaDeviceSynchronize);

  ASSERT_EQ(byte_value[0], 29);
  ASSERT_EQ(byte_value[1], 17);
  ASSERT_EQ(short_value[0], 31);
  ASSERT_EQ(short_value[1], 19);

  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaFree, byte_value);
  CAMP_CUDA_API_INVOKE_AND_CHECK(cudaFree, short_value);
}
#endif
#endif

