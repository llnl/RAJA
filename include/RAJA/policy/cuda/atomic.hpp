/*!
 ******************************************************************************
 *
 * \file
 *
 * \brief   RAJA header file defining atomic operations for CUDA
 *
 ******************************************************************************
 */

//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#ifndef RAJA_policy_cuda_atomic_HPP
#define RAJA_policy_cuda_atomic_HPP

#include "RAJA/config.hpp"

#if defined(RAJA_ENABLE_CUDA)

#include <stdexcept>
#include <type_traits>
#include <utility>

#include <cuda/atomic>

#include "camp/list.hpp"

#include "RAJA/policy/sequential/atomic.hpp"
#include "RAJA/policy/atomic_builtin.hpp"

#if defined(RAJA_OPENMP_ACTIVE)
#include "RAJA/policy/openmp/atomic.hpp"
#endif

#include "RAJA/util/EnableIf.hpp"
#include "RAJA/util/Operators.hpp"
#include "RAJA/util/TypeConvert.hpp"
#include "RAJA/util/macros.hpp"

namespace RAJA
{


namespace detail
{


/*!
 * Atomic exchange
 */

/*!
 * Type trait for determining if the exchange operator should be implemented
 * using a builtin
 */
template<typename T>
struct cuda_useBuiltinExchange
{
  static constexpr bool value = std::is_same<T, int>::value ||
                                std::is_same<T, unsigned int>::value ||
                                std::is_same<T, unsigned long long>::value ||
                                std::is_same<T, float>::value;
};

/*!
 * Type trait for determining if the exchange operator should be implemented
 * by reinterpreting inputs to types that the builtin exchange supports
 */
template<typename T>
struct cuda_useReinterpretExchange
{
  static constexpr bool value = !cuda_useBuiltinExchange<T>::value &&
                                (sizeof(T) == sizeof(unsigned int) ||
                                 sizeof(T) == sizeof(unsigned long long));

  using type = std::conditional_t<sizeof(T) == sizeof(unsigned int),
                                  unsigned int,
                                  unsigned long long>;
};

/*!
 * Alias for determining the integral type of the same size as the given type
 */
template<typename T>
using cuda_useReinterpretExchange_t =
    typename cuda_useReinterpretExchange<T>::type;

/*!
 * Performs an atomic exchange and returns the old value.
 */
template<typename T>
RAJA_INLINE __device__ T cuda_atomicExchange(T* acc, T value)
{
  if constexpr (cuda_useBuiltinExchange<T>::value)
  {
    return ::atomicExch(acc, value);
  }
  else
  {
    static_assert(cuda_useReinterpretExchange<T>::value,
                  "CUDA atomic exchange requires a supported type size");
    using R = cuda_useReinterpretExchange_t<T>;

    return RAJA::util::reinterp_A_as_B<R, T>(cuda_atomicExchange(
        reinterpret_cast<R*>(acc), RAJA::util::reinterp_A_as_B<T, R>(value)));
  }
}

/*!
 * Atomic load
 */
template<typename T>
RAJA_INLINE __device__ T cuda_atomicLoad(T* acc)
{
  return ::cuda::atomic_ref<T, ::cuda::thread_scope_device>(*acc).load(
      ::cuda::memory_order_relaxed);
}

/*!
 * Atomic compare and swap
 */

/*!
 * Type trait for determining if the compare and swap operator should be
 * implemented using a builtin
 */
template<typename T>
struct cuda_useBuiltinCAS
{
  static constexpr bool value =
#if __CUDA_ARCH__ >= 700
      std::is_same<T, unsigned short int>::value ||
#endif
      std::is_same<T, int>::value || std::is_same<T, unsigned int>::value ||
      std::is_same<T, unsigned long long>::value;
};

/*!
 * Type trait for determining if the compare and swap operator should be
 * implemented by reinterpreting inputs to types that the builtin compare
 * and swap supports
 */
template<typename T>
struct cuda_useReinterpretCAS
{
  static constexpr bool value = !cuda_useBuiltinCAS<T>::value &&
                                (
#if __CUDA_ARCH__ >= 700
                                    sizeof(T) == sizeof(unsigned short) ||
#endif
                                    sizeof(T) == sizeof(unsigned int) ||
                                    sizeof(T) == sizeof(unsigned long long));

  using type =
#if __CUDA_ARCH__ >= 700
      std::conditional_t<sizeof(T) == sizeof(unsigned short),
                         unsigned short,
#endif
                         std::conditional_t<sizeof(T) == sizeof(unsigned int),
                                            unsigned int,
                                            unsigned long long>
#if __CUDA_ARCH__ >= 700
                         >
#endif
      ;
};

/*!
 * Alias for determining the integral type of the same size as the given type
 */
template<typename T>
using cuda_useReinterpretCAS_t = typename cuda_useReinterpretCAS<T>::type;

template<typename T>
RAJA_INLINE __device__ T cuda_atomicCAS(T* acc, T compare, T value)
{
  if constexpr (cuda_useBuiltinCAS<T>::value)
  {
    return ::atomicCAS(acc, compare, value);
  }
  else
  {
    static_assert(cuda_useReinterpretCAS<T>::value,
                  "CUDA atomic CAS requires a supported type size");
    using R = cuda_useReinterpretCAS_t<T>;

    return RAJA::util::reinterp_A_as_B<R, T>(cuda_atomicCAS(
        reinterpret_cast<R*>(acc), RAJA::util::reinterp_A_as_B<T, R>(compare),
        RAJA::util::reinterp_A_as_B<T, R>(value)));
  }
}

/*!
 * Generic impementation of any atomic 32-bit or 64-bit operator.
 * Implementation uses the existing CUDA supplied unsigned 32-bit or 64-bit CAS
 * operator. Returns the OLD value that was replaced by the result of this
 * operation.
 */
template<typename T, typename Oper>
RAJA_INLINE __device__ T cuda_atomicCAS_loop(T* acc, Oper&& oper)
{
  T old = cuda_atomicLoad(acc);
  T expected;

  do
  {
    expected = old;
    old      = cuda_atomicCAS(acc, expected, oper(expected));
  } while (!RAJA::util::bit_equal(old, expected));

  return old;
}

/*!
 * Generic impementation of any atomic 32-bit or 64-bit operator with
 * short-circuiting. Implementation uses the existing CUDA supplied unsigned
 * 32-bit or 64-bit CAS operator. Returns the OLD value that was replaced by the
 * result of this operation.
 */
template<typename T, typename Oper, typename ShortCircuit>
RAJA_INLINE __device__ T cuda_atomicCAS_loop(T* acc,
                                             Oper&& oper,
                                             ShortCircuit&& sc)
{
  T old = cuda_atomicLoad(acc);

  if (sc(old))
  {
    return old;
  }

  T expected;

  do
  {
    expected = old;
    old      = cuda_atomicCAS(acc, expected, oper(expected));
  } while (!RAJA::util::bit_equal(old, expected) && !sc(old));

  return old;
}

/*!
 * Atomic addition
 */
using cuda_atomicAdd_builtin_types = ::camp::list<int,
                                                  unsigned int,
                                                  unsigned long long int,
                                                  float
#if __CUDA_ARCH__ >= 600
                                                  ,
                                                  double
#endif
                                                  >;

/*!
 * Atomic subtract
 */
using cuda_atomicSub_via_Sub_builtin_types = ::camp::list<int, unsigned int>;

using cuda_atomicSub_via_Add_builtin_types =
    ::camp::list<unsigned long long int,
                 float
#if __CUDA_ARCH__ >= 600
                 ,
                 double
#endif
                 >;

/*!
 * Atomic min/max
 */
using cuda_atomicMinMax_builtin_types = ::camp::list<int,
                                                     unsigned int
#if __CUDA_ARCH__ >= 500
                                                     ,
                                                     long long int,
                                                     unsigned long long int
#endif
                                                     >;


/*!
 * Atomic increment/decrement with reset
 */
using cuda_atomicIncDecReset_builtin_types = ::camp::list<unsigned int>;

/*!
 * Atomic bitwise functions (and, or, xor)
 */
using cuda_atomicBit_builtin_types =
    ::camp::list<int, unsigned int, unsigned long long int>;

}  // namespace detail

/*!
 * Catch-all policy passes off to CUDA's builtin atomics.
 *
 * This catch-all will only work for types supported by the compiler.
 * Specialization below can adapt for some unsupported types.
 *
 * These are atomic in cuda device code and non-atomic otherwise
 */
RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicLoad(cuda_atomic_explicit<host_policy>,
                                          T* acc)
{
#ifdef __CUDA_ARCH__
  return detail::cuda_atomicLoad(acc);
#else
  return RAJA::atomicLoad(host_policy {}, acc);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE void atomicStore(cuda_atomic_explicit<host_policy>,
                                              T* acc,
                                              T value)
{
#ifdef __CUDA_ARCH__
  ::cuda::atomic_ref<T, ::cuda::thread_scope_device>(*acc).store(
      value, ::cuda::memory_order_relaxed);
#else
  RAJA::atomicStore(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicAdd(cuda_atomic_explicit<host_policy>,
                                         T* acc,
                                         T value)
{
#ifdef __CUDA_ARCH__
  if constexpr (RAJA::util::is_any_of<
                    T, detail::cuda_atomicAdd_builtin_types>::value)
  {
    return ::atomicAdd(acc, value);
  }
  else
  {
    return detail::cuda_atomicCAS_loop(acc, [value](T old) {
      return old + value;
    });
  }
#else
  return RAJA::atomicAdd(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicSub(cuda_atomic_explicit<host_policy>,
                                         T* acc,
                                         T value)
{
#ifdef __CUDA_ARCH__
  if constexpr (RAJA::util::is_any_of<
                    T, detail::cuda_atomicSub_via_Sub_builtin_types>::value)
  {
    return ::atomicSub(acc, value);
  }
  else if constexpr (RAJA::util::is_any_of<
                         T,
                         detail::cuda_atomicSub_via_Add_builtin_types>::value)
  {
    return ::atomicAdd(acc, -value);
  }
  else
  {
    return detail::cuda_atomicCAS_loop(acc, [value](T old) {
      return old - value;
    });
  }
#else
  return RAJA::atomicSub(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicMin(cuda_atomic_explicit<host_policy>,
                                         T* acc,
                                         T value)
{
#ifdef __CUDA_ARCH__
  if constexpr (RAJA::util::is_any_of<
                    T, detail::cuda_atomicMinMax_builtin_types>::value)
  {
    return ::atomicMin(acc, value);
  }
  else
  {
    return detail::cuda_atomicCAS_loop(
        acc,
        [value](T old) {
          return value < old ? value : old;
        },
        [value](T current) {
          return current <= value;
        });
  }
#else
  return RAJA::atomicMin(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicMax(cuda_atomic_explicit<host_policy>,
                                         T* acc,
                                         T value)
{
#ifdef __CUDA_ARCH__
  if constexpr (RAJA::util::is_any_of<
                    T, detail::cuda_atomicMinMax_builtin_types>::value)
  {
    return ::atomicMax(acc, value);
  }
  else
  {
    return detail::cuda_atomicCAS_loop(
        acc,
        [value](T old) {
          return old < value ? value : old;
        },
        [value](T current) {
          return value <= current;
        });
  }
#else
  return RAJA::atomicMax(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicInc(cuda_atomic_explicit<host_policy>,
                                         T* acc,
                                         T value)
{
#ifdef __CUDA_ARCH__
  // See:
  // http://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#atomicinc
  if constexpr (RAJA::util::is_any_of<
                    T, detail::cuda_atomicIncDecReset_builtin_types>::value)
  {
    return ::atomicInc(acc, value);
  }
  else
  {
    return detail::cuda_atomicCAS_loop(acc, [value](T old) {
      return value <= old ? static_cast<T>(0) : old + static_cast<T>(1);
    });
  }
#else
  return RAJA::atomicInc(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicInc(cuda_atomic_explicit<host_policy>,
                                         T* acc)
{
  return RAJA::atomicAdd(cuda_atomic_explicit<host_policy> {}, acc,
                         static_cast<T>(1));
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicDec(cuda_atomic_explicit<host_policy>,
                                         T* acc,
                                         T value)
{
#ifdef __CUDA_ARCH__
  // See:
  // http://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#atomicdec
  if constexpr (RAJA::util::is_any_of<
                    T, detail::cuda_atomicIncDecReset_builtin_types>::value)
  {
    return ::atomicDec(acc, value);
  }
  else
  {
    return detail::cuda_atomicCAS_loop(acc, [value](T old) {
      return old == static_cast<T>(0) || value < old ? value
                                                     : old - static_cast<T>(1);
    });
  }
#else
  return RAJA::atomicDec(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicDec(cuda_atomic_explicit<host_policy>,
                                         T* acc)
{
  return RAJA::atomicSub(cuda_atomic_explicit<host_policy> {}, acc,
                         static_cast<T>(1));
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicAnd(cuda_atomic_explicit<host_policy>,
                                         T* acc,
                                         T value)
{
#ifdef __CUDA_ARCH__
  if constexpr (RAJA::util::is_any_of<
                    T, detail::cuda_atomicBit_builtin_types>::value)
  {
    return ::atomicAnd(acc, value);
  }
  else
  {
    return detail::cuda_atomicCAS_loop(acc, [value](T old) {
      return old & value;
    });
  }
#else
  return RAJA::atomicAnd(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicOr(cuda_atomic_explicit<host_policy>,
                                        T* acc,
                                        T value)
{
#ifdef __CUDA_ARCH__
  if constexpr (RAJA::util::is_any_of<
                    T, detail::cuda_atomicBit_builtin_types>::value)
  {
    return ::atomicOr(acc, value);
  }
  else
  {
    return detail::cuda_atomicCAS_loop(acc, [value](T old) {
      return old | value;
    });
  }
#else
  return RAJA::atomicOr(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicXor(cuda_atomic_explicit<host_policy>,
                                         T* acc,
                                         T value)
{
#ifdef __CUDA_ARCH__
  if constexpr (RAJA::util::is_any_of<
                    T, detail::cuda_atomicBit_builtin_types>::value)
  {
    return ::atomicXor(acc, value);
  }
  else
  {
    return detail::cuda_atomicCAS_loop(acc, [value](T old) {
      return old ^ value;
    });
  }
#else
  return RAJA::atomicXor(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicExchange(cuda_atomic_explicit<host_policy>,
                                              T* acc,
                                              T value)
{
#ifdef __CUDA_ARCH__
  return detail::cuda_atomicExchange(acc, value);
#else
  return RAJA::atomicExchange(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T
atomicCAS(cuda_atomic_explicit<host_policy>, T* acc, T compare, T value)
{
#ifdef __CUDA_ARCH__
  return detail::cuda_atomicCAS(acc, compare, value);
#else
  return RAJA::atomicCAS(host_policy {}, acc, compare, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename Operation, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicGeneric(cuda_atomic_explicit<host_policy>,
                                             T* acc,
                                             Operation&& operation)
{
#ifdef __CUDA_ARCH__
  return detail::cuda_atomicCAS_loop(acc, std::forward<Operation>(operation));
#else
  return RAJA::atomicGeneric(host_policy {}, acc,
                             std::forward<Operation>(operation));
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T,
         typename Operation,
         std::predicate<T> StopPredicate,
         typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicGeneric(cuda_atomic_explicit<host_policy>,
                                             T* acc,
                                             Operation&& operation,
                                             StopPredicate&& stop)
{
#ifdef __CUDA_ARCH__
  return detail::cuda_atomicCAS_loop(acc, std::forward<Operation>(operation),
                                     std::forward<StopPredicate>(stop));
#else
  return RAJA::atomicGeneric(host_policy {}, acc,
                             std::forward<Operation>(operation),
                             std::forward<StopPredicate>(stop));
#endif
}

}  // namespace RAJA


#endif  // RAJA_ENABLE_CUDA
#endif  // guard
