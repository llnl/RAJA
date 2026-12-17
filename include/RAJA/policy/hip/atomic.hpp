/*!
 ******************************************************************************
 *
 * \file
 *
 * \brief   RAJA header file defining atomic operations for HIP
 *
 * HIP atomic functions reference:
 * https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html#atomic-functions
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

#ifndef RAJA_policy_hip_atomic_HPP
#define RAJA_policy_hip_atomic_HPP

#include "RAJA/config.hpp"

#if defined(RAJA_ENABLE_HIP)

#include <concepts>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "hip/hip_runtime.h"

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
 * Types common to the documented atomicAdd, atomicSub, atomicExch, and
 * atomicCAS overloads.
 */
template<typename T>
struct hip_useBuiltinCommon
{
  static constexpr bool value = std::is_same<T, int>::value ||
                                std::is_same<T, unsigned int>::value ||
                                std::is_same<T, unsigned long>::value ||
                                std::is_same<T, unsigned long long>::value ||
                                std::is_same<T, float>::value ||
                                std::is_same<T, double>::value;
};

/*!
 * Type trait for determining if atomicCAS and atomicExch should reinterpret
 * inputs as a supported type of the same size.
 */
template<typename T>
struct hip_useReinterpretCommon
{
  static constexpr bool value = !hip_useBuiltinCommon<T>::value &&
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
using hip_useReinterpretCommon_t = typename hip_useReinterpretCommon<T>::type;

#if defined(__has_builtin) &&                                                  \
    (__has_builtin(__hip_atomic_load) || __has_builtin(__hip_atomic_store))

/*!
 * Type trait for determining if atomic load and store should use builtins.
 */
template<typename T>
struct hip_useBuiltinLoadStore
{
  static constexpr bool value =
      (std::is_integral<T>::value || std::is_enum<T>::value) &&
      (sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8);
};

/*!
 * Type trait for determining if load and store should reinterpret inputs
 * as types supported by HIP intrinsics
 */
template<typename T>
struct hip_useReinterpretLoad
{
  static constexpr bool value = !std::is_integral<T>::value &&
                                !std::is_enum<T>::value &&
                                ((sizeof(T) == 1
#if !defined(UINT8_MAX)
                                  && sizeof(unsigned char) == 1
#endif
                                  ) ||
                                 (sizeof(T) == 2
#if !defined(UINT16_MAX)
                                  && sizeof(unsigned short) == 2
#endif
                                  ) ||
                                 (sizeof(T) == 4
#if !defined(UINT32_MAX)
                                  && sizeof(unsigned int) == 4
#endif
                                  ) ||
                                 (sizeof(T) == 8
#if !defined(UINT64_MAX)
                                  && sizeof(unsigned long long) == 8
#endif
                                  ));

  using type =
      std::conditional_t<sizeof(T) == 1,
#if defined(UINT8_MAX)
                         uint8_t,
#else
                         unsigned char,
#endif
                         std::conditional_t<sizeof(T) == 2,
#if defined(UINT16_MAX)
                                            uint16_t,
#else
                                            unsigned short,
#endif
                                            std::conditional_t<sizeof(T) == 4,
#if defined(UINT32_MAX)
                                                               uint32_t,
#else
                                                               unsigned int,
#endif
#if defined(UINT64_MAX)
                                                               uint64_t>>>;
#else
                                                               unsigned long long>>>;
#endif
};

template<typename T>
using hip_useReinterpretStore = hip_useReinterpretLoad<T>;

/*!
 * Alias for determining the integral type of the same size as the given type
 */
template<typename T>
using hip_useReinterpretLoad_t = typename hip_useReinterpretLoad<T>::type;

template<typename T>
using hip_useReinterpretStore_t = typename hip_useReinterpretStore<T>::type;

#endif

/*!
 * Type trait for determining if atomicMin and atomicMax should use builtins.
 */
template<typename T>
struct hip_useBuiltinMinMax
{
  static constexpr bool value = hip_useBuiltinCommon<T>::value ||
                                std::is_same<T, long long>::value;
};

/*!
 * Type trait for determining if bitwise atomic operators should use builtins.
 */
template<typename T>
struct hip_useBuiltinBit
{
  static constexpr bool value = std::is_same<T, int>::value ||
                                std::is_same<T, unsigned int>::value ||
                                std::is_same<T, unsigned long>::value ||
                                std::is_same<T, unsigned long long>::value;
};

}  // namespace detail

/*!
 * Catch-all policy passes off to HIP's builtin atomics.
 *
 * This catch-all will only work for types supported by the compiler.
 * Specialization below can adapt for some unsupported types.
 *
 * These use HIP atomics in device code or the specified host_policy
 * in host code.
 */

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T
atomicLoad([[maybe_unused]] hip_atomic_explicit<host_policy> policy, T* acc)
{
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__has_builtin) && __has_builtin(__hip_atomic_load)
  if constexpr (detail::hip_useBuiltinLoadStore<T>::value)
  {
    return __hip_atomic_load(acc, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  else
  {
    static_assert(detail::hip_useReinterpretLoad<T>::value,
                  "HIP atomic load requires a supported type size");
    using R = detail::hip_useReinterpretLoad_t<T>;

    return RAJA::util::reinterp_A_as_B<R, T>(
        RAJA::atomicLoad(policy, reinterpret_cast<R*>(acc)));
  }
#else
  static_assert(sizeof(T) == sizeof(unsigned int) ||
                    sizeof(T) == sizeof(unsigned long long),
                "HIP atomic load requires a supported type size");
  using R = detail::hip_useReinterpretCommon_t<T>;

  return RAJA::util::reinterp_A_as_B<R, T>(
      ::atomicOr(reinterpret_cast<R*>(acc), static_cast<R>(0)));
#endif
#else
  return RAJA::atomicLoad(host_policy {}, acc);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE void atomicStore(
    [[maybe_unused]] hip_atomic_explicit<host_policy> policy,
    T* acc,
    T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__has_builtin) && __has_builtin(__hip_atomic_store)
  if constexpr (detail::hip_useBuiltinLoadStore<T>::value)
  {
    __hip_atomic_store(acc, value, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  else
  {
    static_assert(detail::hip_useReinterpretStore<T>::value,
                  "HIP atomic store requires a supported type size");
    using R = detail::hip_useReinterpretStore_t<T>;

    RAJA::atomicStore(policy, reinterpret_cast<R*>(acc),
                      RAJA::util::reinterp_A_as_B<T, R>(value));
  }
#else
  static_assert(sizeof(T) == sizeof(unsigned int) ||
                    sizeof(T) == sizeof(unsigned long long),
                "HIP atomic store requires a supported type size");
  using R = detail::hip_useReinterpretCommon_t<T>;

  ::atomicExch(reinterpret_cast<R*>(acc),
               RAJA::util::reinterp_A_as_B<T, R>(value));
#endif
#else
  RAJA::atomicStore(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicExchange(hip_atomic_explicit<host_policy>,
                                              T* acc,
                                              T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (detail::hip_useBuiltinCommon<T>::value)
  {
    return ::atomicExch(acc, value);
  }
  else
  {
    static_assert(detail::hip_useReinterpretCommon<T>::value,
                  "HIP atomic exchange requires a supported type size");
    using R = detail::hip_useReinterpretCommon_t<T>;

    return RAJA::util::reinterp_A_as_B<R, T>(::atomicExch(
        reinterpret_cast<R*>(acc), RAJA::util::reinterp_A_as_B<T, R>(value)));
  }
#else
  return RAJA::atomicExchange(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T
atomicCAS(hip_atomic_explicit<host_policy>, T* acc, T compare, T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (detail::hip_useBuiltinCommon<T>::value)
  {
    return ::atomicCAS(acc, compare, value);
  }
  else
  {
    static_assert(detail::hip_useReinterpretCommon<T>::value,
                  "HIP atomic CAS requires a supported type size");
    using R = detail::hip_useReinterpretCommon_t<T>;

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
atomicGeneric([[maybe_unused]] hip_atomic_explicit<host_policy> policy,
              T* acc,
              Operation&& operation)
{
#if defined(__HIP_DEVICE_COMPILE__)
  T old = RAJA::atomicLoad(policy, acc);
  T expected;

  do
  {
    expected = old;
    old      = RAJA::atomicCAS(policy, acc, expected, operation(expected));
  } while (!RAJA::util::bit_equal(old, expected));

  return old;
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
atomicGeneric([[maybe_unused]] hip_atomic_explicit<host_policy> policy,
              T* acc,
              Operation&& operation,
              StopPredicate&& stop)
{
#if defined(__HIP_DEVICE_COMPILE__)
  T old = RAJA::atomicLoad(policy, acc);

  if (stop(old))
  {
    return old;
  }

  T expected;

  do
  {
    expected = old;
    old      = RAJA::atomicCAS(policy, acc, expected, operation(expected));
  } while (!RAJA::util::bit_equal(old, expected) && !stop(old));

  return old;
#else
  return RAJA::atomicGeneric(host_policy {}, acc,
                             std::forward<Operation>(operation),
                             std::forward<StopPredicate>(stop));
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T
atomicAdd([[maybe_unused]] hip_atomic_explicit<host_policy> policy,
          T* acc,
          T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (detail::hip_useBuiltinCommon<T>::value)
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
atomicSub([[maybe_unused]] hip_atomic_explicit<host_policy> policy,
          T* acc,
          T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (detail::hip_useBuiltinCommon<T>::value)
  {
    return ::atomicSub(acc, value);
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
atomicMin([[maybe_unused]] hip_atomic_explicit<host_policy> policy,
          T* acc,
          T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (detail::hip_useBuiltinMinMax<T>::value)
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
          return !(value < current);
        });
  }
#else
  return RAJA::atomicMin(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T
atomicMax([[maybe_unused]] hip_atomic_explicit<host_policy> policy,
          T* acc,
          T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (detail::hip_useBuiltinMinMax<T>::value)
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
          return !(current < value);
        });
  }
#else
  return RAJA::atomicMax(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T
atomicInc([[maybe_unused]] hip_atomic_explicit<host_policy> policy,
          T* acc,
          T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (std::is_same<T, unsigned int>::value)
  {
    return ::atomicInc(acc, value);
  }
  else
  {
    return RAJA::atomicGeneric(policy, acc, [value](T old) {
      return !(old < value) ? static_cast<T>(0) : old + static_cast<T>(1);
    });
  }
#else
  return RAJA::atomicInc(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T
atomicInc([[maybe_unused]] hip_atomic_explicit<host_policy> policy, T* acc)
{
#if defined(__HIP_DEVICE_COMPILE__)
  return RAJA::atomicAdd(policy, acc, static_cast<T>(1));
#else
  return RAJA::atomicInc(host_policy {}, acc);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T
atomicDec([[maybe_unused]] hip_atomic_explicit<host_policy> policy,
          T* acc,
          T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (std::is_same<T, unsigned int>::value)
  {
    return ::atomicDec(acc, value);
  }
  else
  {
    return RAJA::atomicGeneric(policy, acc, [value](T old) {
      return old == static_cast<T>(0) || value < old
                 ? value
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
atomicDec([[maybe_unused]] hip_atomic_explicit<host_policy> policy, T* acc)
{
#if defined(__HIP_DEVICE_COMPILE__)
  return RAJA::atomicSub(policy, acc, static_cast<T>(1));
#else
  return RAJA::atomicDec(host_policy {}, acc);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T
atomicAnd([[maybe_unused]] hip_atomic_explicit<host_policy> policy,
          T* acc,
          T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (detail::hip_useBuiltinBit<T>::value)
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
atomicOr([[maybe_unused]] hip_atomic_explicit<host_policy> policy,
         T* acc,
         T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (detail::hip_useBuiltinBit<T>::value)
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
atomicXor([[maybe_unused]] hip_atomic_explicit<host_policy> policy,
          T* acc,
          T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (detail::hip_useBuiltinBit<T>::value)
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


#endif  // RAJA_ENABLE_HIP
#endif  // guard
