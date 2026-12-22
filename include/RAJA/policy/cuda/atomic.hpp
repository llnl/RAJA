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

#include <concepts>
#include <type_traits>
#include <utility>

#include <cuda/atomic>

#include "RAJA/policy/sequential/atomic.hpp"
#include "RAJA/policy/atomic_builtin.hpp"

#if defined(RAJA_OPENMP_ACTIVE)
#include "RAJA/policy/openmp/atomic.hpp"
#endif

#include "RAJA/util/TypeConvert.hpp"
#include "RAJA/util/macros.hpp"

namespace RAJA
{


namespace detail
{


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
  // clang-format off
  static constexpr bool value =
      std::is_same_v<T, unsigned short int> ||
      std::is_same_v<T, int> ||
      std::is_same_v<T, unsigned int> ||
      std::is_same_v<T, unsigned long long>;
  // clang-format on
};

/*!
 * Type trait for determining if the compare and swap operator should be
 * implemented by reinterpreting inputs to types that the builtin compare
 * and swap supports
 */
template<typename T>
struct cuda_useReinterpretCAS
{
  // clang-format off
  static constexpr bool value =
      !cuda_useBuiltinCAS<T>::value &&
      (sizeof(T) == sizeof(unsigned short) ||
       sizeof(T) == sizeof(unsigned int) ||
       sizeof(T) == sizeof(unsigned long long));
  // clang-format on

  using type =
      std::conditional_t<sizeof(T) == sizeof(unsigned short),
                         unsigned short,
                         std::conditional_t<sizeof(T) == sizeof(unsigned int),
                                            unsigned int,
                                            unsigned long long>>;
};

/*!
 * Alias for determining the integral type of the same size as the given type
 */
template<typename T>
using cuda_useReinterpretCAS_t = typename cuda_useReinterpretCAS<T>::type;

/*!
 * Atomic addition
 */
template<typename T>
struct cuda_useBuiltinAdd
{
  // clang-format off
  static constexpr bool value =
      std::is_same_v<T, int> ||
      std::is_same_v<T, unsigned int> ||
      std::is_same_v<T, unsigned long long> ||
      std::is_same_v<T, float> ||
      std::is_same_v<T, double>;
  // clang-format on
};

/*!
 * Atomic subtract
 */
template<typename T>
struct cuda_useBuiltinSub
{
  // clang-format off
  static constexpr bool value =
      std::is_same_v<T, int> ||
      std::is_same_v<T, unsigned int>;
  // clang-format on
};

/*!
 * Atomic min/max
 */
template<typename T>
struct cuda_useBuiltinMinMax
{
  // clang-format off
  static constexpr bool value =
      std::is_same_v<T, int> ||
      std::is_same_v<T, unsigned int> ||
      std::is_same_v<T, long long> ||
      std::is_same_v<T, unsigned long long>;
  // clang-format on
};

/*!
 * Atomic increment/decrement with reset
 */
template<typename T>
struct cuda_useBuiltinIncDecReset
{
  // clang-format off
  static constexpr bool value =
      std::is_same_v<T, unsigned int>;
  // clang-format on
};

/*!
 * Type trait for determining if the bitwise atomic operators (and, or, xor)
 * should use a builtin
 */
template<typename T>
struct cuda_useBuiltinBit
{
  // clang-format off
  static constexpr bool value =
      std::is_same_v<T, int> ||
      std::is_same_v<T, unsigned int> ||
      std::is_same_v<T, unsigned long long>;
  // clang-format on
};

}  // namespace detail

/*!
 * Catch-all policy passes off to CUDA's builtin atomics.
 *
 * This catch-all will only work for types supported by the compiler.
 * Specialization below can adapt for some unsupported types.
 *
 * These use CUDA atomics in device code or the specified host_policy
 * in host code.
 */
RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicLoad(cuda_atomic_explicit<host_policy>,
                                          T* acc)
{
#ifdef __CUDA_ARCH__
  return ::cuda::atomic_ref<T, ::cuda::thread_scope_device>(*acc).load(
      ::cuda::memory_order_relaxed);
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
RAJA_INLINE RAJA_HOST_DEVICE T atomicExchange(cuda_atomic_explicit<host_policy>,
                                              T* acc,
                                              T value)
{
#ifdef __CUDA_ARCH__
  constexpr bool supported_size =
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
      // CUDA 12.8's atomic_ref exchange adds support for 1 and 2 byte types.
      sizeof(T) == 1 || sizeof(T) == 2 ||
#endif
      sizeof(T) == 4 || sizeof(T) == 8;

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12060 && CUDART_VERSION < 12070
  // CUDA 12.6's atomic_ref exchange has no overload for enum types.
  constexpr bool use_enum_workaround = std::is_enum_v<T>;
#else
  constexpr bool use_enum_workaround = false;
#endif

  // Avoid instantiating cuda::atomic_ref for unsupported types so the
  // assertion below is not obscured by additional library diagnostics.
  if constexpr (!std::is_default_constructible_v<T> ||
                !std::is_trivially_copyable_v<T> || !supported_size)
  {
    static_assert(std::is_default_constructible_v<T> &&
                      std::is_trivially_copyable_v<T> && supported_size,
                  "CUDA atomic exchange requires a default constructible, "
                  "trivially copyable type; supported sizes are 4 and 8 bytes, "
                  "plus 1 and 2 bytes starting with CUDA 12.8; the target "
                  "address must also be properly aligned");
    return value;
  }
  else if constexpr (use_enum_workaround)
  {
    // Exchange the enum's bits as a word, as CUDA 12.9's atomic_ref does.
    using R =
        std::conditional_t<sizeof(T) == 4, unsigned int, unsigned long long>;

    return RAJA::util::reinterp_A_as_B<R, T>(::atomicExch(
        reinterpret_cast<R*>(acc), RAJA::util::reinterp_A_as_B<T, R>(value)));
  }
  else
  {
    return ::cuda::atomic_ref<T, ::cuda::thread_scope_device>(*acc).exchange(
        value, ::cuda::memory_order_relaxed);
  }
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
  if constexpr (detail::cuda_useBuiltinCAS<T>::value)
  {
    return ::atomicCAS(acc, compare, value);
  }
  else
  {
    static_assert(detail::cuda_useReinterpretCAS<T>::value,
                  "CUDA atomic CAS requires a supported type size");
    using R = detail::cuda_useReinterpretCAS_t<T>;

    return RAJA::util::reinterp_A_as_B<R, T>(::atomicCAS(
        reinterpret_cast<R*>(acc), RAJA::util::reinterp_A_as_B<T, R>(compare),
        RAJA::util::reinterp_A_as_B<T, R>(value)));
  }
#else
  return RAJA::atomicCAS(host_policy {}, acc, compare, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename Operation, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T
atomicGeneric([[maybe_unused]] cuda_atomic_explicit<host_policy> policy,
              T* acc,
              Operation&& operation)
{
#ifdef __CUDA_ARCH__
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12060 && CUDART_VERSION < 12070
  if constexpr (std::is_enum_v<T>)
  {
    // CUDA 12.6's atomic_ref compare_exchange_weak has no enum overload.
    using R = std::underlying_type_t<T>;

    ::cuda::atomic_ref<R, ::cuda::thread_scope_device> ref(
        *reinterpret_cast<R*>(acc));

    R old = ref.load(::cuda::memory_order_relaxed);

    while (true)
    {
      T current = RAJA::util::reinterp_A_as_B<R, T>(old);
      T next = operation(current);
      R desired = RAJA::util::reinterp_A_as_B<T, R>(next);

      if (ref.compare_exchange_weak(old, desired,
                                    ::cuda::memory_order_relaxed))
      {
        return current;
      }
    }
  }
  else
#endif
  {
    ::cuda::atomic_ref<T, ::cuda::thread_scope_device> ref(*acc);
    T old = ref.load(::cuda::memory_order_relaxed);

    while (true)
    {
      T desired = operation(old);

      if (ref.compare_exchange_weak(old, desired,
                                    ::cuda::memory_order_relaxed))
      {
        return old;
      }
    }
  }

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
RAJA_INLINE RAJA_HOST_DEVICE T
atomicGeneric([[maybe_unused]] cuda_atomic_explicit<host_policy> policy,
              T* acc,
              Operation&& operation,
              StopPredicate&& stop)
{
#ifdef __CUDA_ARCH__
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12060 && CUDART_VERSION < 12070
  if constexpr (std::is_enum_v<T>)
  {
    // CUDA 12.6's atomic_ref compare_exchange_weak has no enum overload.
    using R = std::underlying_type_t<T>;

    ::cuda::atomic_ref<R, ::cuda::thread_scope_device> ref(
        *reinterpret_cast<R*>(acc));

    R old = ref.load(::cuda::memory_order_relaxed);

    while (true)
    {
      T current = RAJA::util::reinterp_A_as_B<R, T>(old);

      if (stop(current))
      {
        return current;
      }

      T next = operation(current);
      R desired = RAJA::util::reinterp_A_as_B<T, R>(next);

      if (ref.compare_exchange_weak(old, desired,
                                    ::cuda::memory_order_relaxed))
      {
        return current;
      }
    }
  }
  else
#endif
  {
    ::cuda::atomic_ref<T, ::cuda::thread_scope_device> ref(*acc);
    T old = ref.load(::cuda::memory_order_relaxed);

    while (true)
    {
      if (stop(old))
      {
        return old;
      }

      T desired = operation(old);

      if (ref.compare_exchange_weak(old, desired,
                                    ::cuda::memory_order_relaxed))
      {
        return old;
      }
    }
  }

#else
  return RAJA::atomicGeneric(host_policy {}, acc,
                             std::forward<Operation>(operation),
                             std::forward<StopPredicate>(stop));
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T
atomicAdd([[maybe_unused]] cuda_atomic_explicit<host_policy> policy,
          T* acc,
          T value)
{
#ifdef __CUDA_ARCH__
  if constexpr (detail::cuda_useBuiltinAdd<T>::value)
  {
    return ::atomicAdd(acc, value);
  }
  else
  {
    return RAJA::atomicGeneric(policy, acc, [value](T old) {
      return old + value;
    });
  }
#else
  return RAJA::atomicAdd(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T
atomicSub([[maybe_unused]] cuda_atomic_explicit<host_policy> policy,
          T* acc,
          T value)
{
#ifdef __CUDA_ARCH__
  if constexpr (detail::cuda_useBuiltinSub<T>::value)
  {
    return ::atomicSub(acc, value);
  }
  else if constexpr (detail::cuda_useBuiltinAdd<T>::value)
  {
    return ::atomicAdd(acc, -value);
  }
  else
  {
    return RAJA::atomicGeneric(policy, acc, [value](T old) {
      return old - value;
    });
  }
#else
  return RAJA::atomicSub(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T
atomicMin([[maybe_unused]] cuda_atomic_explicit<host_policy> policy,
          T* acc,
          T value)
{
#ifdef __CUDA_ARCH__
  if constexpr (detail::cuda_useBuiltinMinMax<T>::value)
  {
    return ::atomicMin(acc, value);
  }
  else
  {
    return RAJA::atomicGeneric(
        policy, acc,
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
RAJA_INLINE RAJA_HOST_DEVICE T
atomicMax([[maybe_unused]] cuda_atomic_explicit<host_policy> policy,
          T* acc,
          T value)
{
#ifdef __CUDA_ARCH__
  if constexpr (detail::cuda_useBuiltinMinMax<T>::value)
  {
    return ::atomicMax(acc, value);
  }
  else
  {
    return RAJA::atomicGeneric(
        policy, acc,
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
RAJA_INLINE RAJA_HOST_DEVICE T
atomicInc([[maybe_unused]] cuda_atomic_explicit<host_policy> policy,
          T* acc,
          T value)
{
#ifdef __CUDA_ARCH__
  // See:
  // http://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#atomicinc
  if constexpr (detail::cuda_useBuiltinIncDecReset<T>::value)
  {
    return ::atomicInc(acc, value);
  }
  else
  {
    return RAJA::atomicGeneric(policy, acc, [value](T old) {
      return value <= old ? static_cast<T>(0) : old + static_cast<T>(1);
    });
  }
#else
  return RAJA::atomicInc(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T
atomicInc([[maybe_unused]] cuda_atomic_explicit<host_policy> policy, T* acc)
{
#ifdef __CUDA_ARCH__
  return RAJA::atomicAdd(policy, acc, static_cast<T>(1));
#else
  return RAJA::atomicInc(host_policy {}, acc);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T
atomicDec([[maybe_unused]] cuda_atomic_explicit<host_policy> policy,
          T* acc,
          T value)
{
#ifdef __CUDA_ARCH__
  // See:
  // http://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#atomicdec
  if constexpr (detail::cuda_useBuiltinIncDecReset<T>::value)
  {
    return ::atomicDec(acc, value);
  }
  else
  {
    return RAJA::atomicGeneric(policy, acc, [value](T old) {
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
RAJA_INLINE RAJA_HOST_DEVICE T
atomicDec([[maybe_unused]] cuda_atomic_explicit<host_policy> policy, T* acc)
{
#ifdef __CUDA_ARCH__
  return RAJA::atomicSub(policy, acc, static_cast<T>(1));
#else
  return RAJA::atomicDec(host_policy {}, acc);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T
atomicAnd([[maybe_unused]] cuda_atomic_explicit<host_policy> policy,
          T* acc,
          T value)
{
#ifdef __CUDA_ARCH__
  if constexpr (detail::cuda_useBuiltinBit<T>::value)
  {
    return ::atomicAnd(acc, value);
  }
  else
  {
    return RAJA::atomicGeneric(policy, acc, [value](T old) {
      return old & value;
    });
  }
#else
  return RAJA::atomicAnd(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T
atomicOr([[maybe_unused]] cuda_atomic_explicit<host_policy> policy,
         T* acc,
         T value)
{
#ifdef __CUDA_ARCH__
  if constexpr (detail::cuda_useBuiltinBit<T>::value)
  {
    return ::atomicOr(acc, value);
  }
  else
  {
    return RAJA::atomicGeneric(policy, acc, [value](T old) {
      return old | value;
    });
  }
#else
  return RAJA::atomicOr(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T
atomicXor([[maybe_unused]] cuda_atomic_explicit<host_policy> policy,
          T* acc,
          T value)
{
#ifdef __CUDA_ARCH__
  if constexpr (detail::cuda_useBuiltinBit<T>::value)
  {
    return ::atomicXor(acc, value);
  }
  else
  {
    return RAJA::atomicGeneric(policy, acc, [value](T old) {
      return old ^ value;
    });
  }
#else
  return RAJA::atomicXor(host_policy {}, acc, value);
#endif
}

}  // namespace RAJA


#endif  // RAJA_ENABLE_CUDA
#endif  // guard
