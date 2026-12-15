/*!
 ******************************************************************************
 *
 * \file
 *
 * \brief   RAJA header file defining atomic operations for HIP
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
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "hip/hip_runtime.h"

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

using hip_atomicCommon_builtin_types =
    ::camp::list<int, unsigned int, unsigned long long>;

/*!
 * Type trait for determining if atomic operators should be implemented
 * using builtin functions. This type trait can be used for a lot of atomic
 * operators. More specific type traits are added when needed, such as
 * hip_useBuiltinExchange below.
 */
template<typename T>
struct hip_useBuiltinCommon
{
  static constexpr bool value = std::is_same<T, int>::value ||
                                std::is_same<T, unsigned int>::value ||
                                std::is_same<T, unsigned long long>::value;
};

/*!
 * Type trait for determining if atomic operators should be implemented
 * by reinterpreting inputs to types that the builtin functions support.
 * This type trait can be used for a lot of atomic operators. More specific
 * type traits are added when needed, such as hip_useReinterpretExchange
 * below.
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

/*!
 * Type trait for determining if the exchange operator should be implemented
 * using a builtin
 */
template<typename T>
struct hip_useBuiltinExchange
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
struct hip_useReinterpretExchange
{
  static constexpr bool value = !hip_useBuiltinExchange<T>::value &&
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
using hip_useReinterpretExchange_t =
    typename hip_useReinterpretExchange<T>::type;

#if defined(__has_builtin) &&                                                  \
    (__has_builtin(__hip_atomic_load) || __has_builtin(__hip_atomic_store))

/*!
 * Type trait for determining if the operator should be implemented
 * using an intrinsic
 */
template<typename T>
struct hip_useBuiltinLoad
{
  static constexpr bool value =
      (std::is_integral<T>::value || std::is_enum<T>::value) &&
      (sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8);
};

template<typename T>
using hip_useBuiltinStore = hip_useBuiltinLoad<T>;

/*!
 * Type trait for determining if the operator should be implemented
 * by reinterpreting inputs to types that intrinsics support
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

#else

template<typename T>
using hip_useBuiltinLoad = hip_useBuiltinCommon<T>;

template<typename T>
using hip_useBuiltinStore = hip_useBuiltinExchange<T>;

/*!
 * Alias for determining the integral type of the same size as the given type
 */
template<typename T>
using hip_useReinterpretLoad = hip_useReinterpretCommon<T>;

template<typename T>
using hip_useReinterpretStore = hip_useReinterpretExchange<T>;

#endif

/*!
 * Alias for determining the integral type of the same size as the given type
 */
template<typename T>
using hip_useReinterpretLoad_t = typename hip_useReinterpretLoad<T>::type;

template<typename T>
using hip_useReinterpretStore_t = typename hip_useReinterpretStore<T>::type;

/*!
 * List of types where HIP builtin atomics are used to implement atomicAdd.
 */
using hip_atomicAdd_builtin_types = ::camp::list<int,
                                                 unsigned int,
                                                 unsigned long long,
                                                 float
#ifdef RAJA_ENABLE_HIP_DOUBLE_ATOMICADD
                                                 ,
                                                 double
#endif
                                                 >;

/*!
 * List of types where HIP builtin atomics are used to implement atomicSub.
 */
using hip_atomicSub_builtin_types = ::camp::list<int, unsigned int>;

}  // namespace detail

// atomicStore uses atomicExchange when HIP has no atomic store intrinsic.
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicExchange(hip_atomic_explicit<host_policy>,
                                              T* acc,
                                              T value);

/*!
 * Catch-all policy passes off to HIP's builtin atomics.
 *
 * This catch-all will only work for types supported by the compiler.
 * Specialization below can adapt for some unsupported types.
 *
 * These are atomic in hip device code and non-atomic otherwise
 */

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicLoad(hip_atomic_explicit<host_policy>,
                                          T* acc)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (detail::hip_useBuiltinLoad<T>::value)
  {
#if defined(__has_builtin) && __has_builtin(__hip_atomic_load)
    return __hip_atomic_load(acc, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return ::atomicOr(acc, static_cast<T>(0));
#endif
  }
  else
  {
    static_assert(detail::hip_useReinterpretLoad<T>::value,
                  "HIP atomic load requires a supported type size");
    using R = detail::hip_useReinterpretLoad_t<T>;

    return RAJA::util::reinterp_A_as_B<R, T>(RAJA::atomicLoad(
        hip_atomic_explicit<host_policy> {}, reinterpret_cast<R*>(acc)));
  }
#else
  return RAJA::atomicLoad(host_policy {}, acc);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE void atomicStore(hip_atomic_explicit<host_policy>,
                                              T* acc,
                                              T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (detail::hip_useBuiltinStore<T>::value)
  {
#if defined(__has_builtin) && __has_builtin(__hip_atomic_store)
    __hip_atomic_store(acc, value, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
#else
    RAJA::atomicExchange(hip_atomic_explicit<host_policy> {}, acc, value);
#endif
  }
  else
  {
    static_assert(detail::hip_useReinterpretStore<T>::value,
                  "HIP atomic store requires a supported type size");
    using R = detail::hip_useReinterpretStore_t<T>;

    RAJA::atomicStore(hip_atomic_explicit<host_policy> {},
                      reinterpret_cast<R*>(acc),
                      RAJA::util::reinterp_A_as_B<T, R>(value));
  }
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
  if constexpr (detail::hip_useBuiltinExchange<T>::value)
  {
    return ::atomicExch(acc, value);
  }
  else
  {
    static_assert(detail::hip_useReinterpretExchange<T>::value,
                  "HIP atomic exchange requires a supported type size");
    using R = detail::hip_useReinterpretExchange_t<T>;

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
RAJA_INLINE RAJA_HOST_DEVICE T atomicGeneric(hip_atomic_explicit<host_policy>,
                                             T* acc,
                                             Operation&& operation)
{
#if defined(__HIP_DEVICE_COMPILE__)
  T old = RAJA::atomicLoad(hip_atomic_explicit<host_policy> {}, acc);
  T expected;

  do
  {
    expected = old;
    old      = RAJA::atomicCAS(hip_atomic_explicit<host_policy> {}, acc,
                               expected, operation(expected));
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
RAJA_INLINE RAJA_HOST_DEVICE T atomicGeneric(hip_atomic_explicit<host_policy>,
                                             T* acc,
                                             Operation&& operation,
                                             StopPredicate&& stop)
{
#if defined(__HIP_DEVICE_COMPILE__)
  T old = RAJA::atomicLoad(hip_atomic_explicit<host_policy> {}, acc);

  if (stop(old))
  {
    return old;
  }

  T expected;

  do
  {
    expected = old;
    old = RAJA::atomicCAS(hip_atomic_explicit<host_policy> {}, acc, expected,
                          operation(expected));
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
RAJA_INLINE RAJA_HOST_DEVICE T atomicAdd(hip_atomic_explicit<host_policy>,
                                         T* acc,
                                         T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (RAJA::util::is_any_of<
                    T, detail::hip_atomicAdd_builtin_types>::value)
  {
    return ::atomicAdd(acc, value);
  }
  else
  {
    return RAJA::atomicGeneric(hip_atomic_explicit<host_policy> {}, acc,
                               [value](T old) {
                                 return old + value;
                               });
  }
#else
  return RAJA::atomicAdd(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicSub(hip_atomic_explicit<host_policy>,
                                         T* acc,
                                         T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (RAJA::util::is_any_of<
                    T, detail::hip_atomicSub_builtin_types>::value)
  {
    return ::atomicSub(acc, value);
  }
  else if constexpr (RAJA::util::is_any_of<
                         T, detail::hip_atomicAdd_builtin_types>::value)
  {
    return ::atomicAdd(acc, -value);
  }
  else
  {
    return RAJA::atomicGeneric(hip_atomic_explicit<host_policy> {}, acc,
                               [value](T old) {
                                 return old - value;
                               });
  }
#else
  return RAJA::atomicSub(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicMin(hip_atomic_explicit<host_policy>,
                                         T* acc,
                                         T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (RAJA::util::is_any_of<
                    T, detail::hip_atomicCommon_builtin_types>::value)
  {
    return ::atomicMin(acc, value);
  }
  else
  {
    return RAJA::atomicGeneric(
        hip_atomic_explicit<host_policy> {}, acc,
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
RAJA_INLINE RAJA_HOST_DEVICE T atomicMax(hip_atomic_explicit<host_policy>,
                                         T* acc,
                                         T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (RAJA::util::is_any_of<
                    T, detail::hip_atomicCommon_builtin_types>::value)
  {
    return ::atomicMax(acc, value);
  }
  else
  {
    return RAJA::atomicGeneric(
        hip_atomic_explicit<host_policy> {}, acc,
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
RAJA_INLINE RAJA_HOST_DEVICE T atomicInc(hip_atomic_explicit<host_policy>,
                                         T* acc,
                                         T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  return RAJA::atomicGeneric(
      hip_atomic_explicit<host_policy> {}, acc, [value](T old) {
        return value <= old ? static_cast<T>(0) : old + static_cast<T>(1);
      });
#else
  return RAJA::atomicInc(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicInc(hip_atomic_explicit<host_policy>,
                                         T* acc)
{
#if defined(__HIP_DEVICE_COMPILE__)
  return RAJA::atomicAdd(hip_atomic_explicit<host_policy> {}, acc,
                         static_cast<T>(1));
#else
  return RAJA::atomicInc(host_policy {}, acc);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicDec(hip_atomic_explicit<host_policy>,
                                         T* acc,
                                         T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  return RAJA::atomicGeneric(hip_atomic_explicit<host_policy> {}, acc,
                             [value](T old) {
                               return old == static_cast<T>(0) || value < old
                                          ? value
                                          : old - static_cast<T>(1);
                             });
#else
  return RAJA::atomicDec(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicDec(hip_atomic_explicit<host_policy>,
                                         T* acc)
{
#if defined(__HIP_DEVICE_COMPILE__)
  return RAJA::atomicSub(hip_atomic_explicit<host_policy> {}, acc,
                         static_cast<T>(1));
#else
  return RAJA::atomicDec(host_policy {}, acc);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicAnd(hip_atomic_explicit<host_policy>,
                                         T* acc,
                                         T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (RAJA::util::is_any_of<
                    T, detail::hip_atomicCommon_builtin_types>::value)
  {
    return ::atomicAnd(acc, value);
  }
  else
  {
    return RAJA::atomicGeneric(hip_atomic_explicit<host_policy> {}, acc,
                               [value](T old) {
                                 return old & value;
                               });
  }
#else
  return RAJA::atomicAnd(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicOr(hip_atomic_explicit<host_policy>,
                                        T* acc,
                                        T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (detail::hip_useBuiltinCommon<T>::value)
  {
    return ::atomicOr(acc, value);
  }
  else
  {
    return RAJA::atomicGeneric(hip_atomic_explicit<host_policy> {}, acc,
                               [value](T old) {
                                 return old | value;
                               });
  }
#else
  return RAJA::atomicOr(host_policy {}, acc, value);
#endif
}

RAJA_SUPPRESS_HD_WARN
template<typename T, typename host_policy>
RAJA_INLINE RAJA_HOST_DEVICE T atomicXor(hip_atomic_explicit<host_policy>,
                                         T* acc,
                                         T value)
{
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (RAJA::util::is_any_of<
                    T, detail::hip_atomicCommon_builtin_types>::value)
  {
    return ::atomicXor(acc, value);
  }
  else
  {
    return RAJA::atomicGeneric(hip_atomic_explicit<host_policy> {}, acc,
                               [value](T old) {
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
