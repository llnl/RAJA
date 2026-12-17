/*!
******************************************************************************
*
* \file
*
* \brief Header file providing RAJA SYCL scan implementations.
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

#ifndef RAJA_scan_sycl_HPP
#define RAJA_scan_sycl_HPP

#include "RAJA/config.hpp"

#if defined(RAJA_SYCL_ACTIVE)

#include <iterator>
#include <type_traits>

#include <oneapi/dpl/execution>
#include <oneapi/dpl/numeric>
#include <oneapi/dpl/iterator>

#include "RAJA/util/macros.hpp"
#include "RAJA/util/concepts.hpp"
#include "RAJA/policy/sycl/policy.hpp"
#include "RAJA/pattern/detail/algorithm.hpp"

namespace RAJA
{
namespace impl
{
namespace scan
{

/*!
 * \brief Inclusive in-place scan.
 */
template<typename ExecPolicy, typename Iter, typename BinFn>
RAJA_INLINE concepts::enable_if_t<
    resources::EventProxy<resources::Sycl>,
    type_traits::is_sycl_policy<ExecPolicy>>
inclusive_inplace(resources::Sycl sycl_res,
                  const ExecPolicy&,
                  Iter begin,
                  Iter end,
                  BinFn f)
{
  if (begin != end)
  {
    auto policy =
        oneapi::dpl::execution::make_device_policy(
            sycl_res.get_queue());

    oneapi::dpl::inclusive_scan(policy, begin, end, begin, f);
  }

  return resources::EventProxy<resources::Sycl>(sycl_res);
}

/*!
 * \brief Exclusive in-place scan.
 */
template<typename ExecPolicy,
         typename Iter,
         typename BinFn,
         typename T>
RAJA_INLINE concepts::enable_if_t<
    resources::EventProxy<resources::Sycl>,
    type_traits::is_sycl_policy<ExecPolicy>>
exclusive_inplace(resources::Sycl sycl_res,
                  const ExecPolicy&,
                  Iter begin,
                  Iter end,
                  BinFn f,
                  T v)
{
  using ValueT = typename std::iterator_traits<Iter>::value_type;

  if (begin != end)
  {
    auto policy =
        oneapi::dpl::execution::make_device_policy(
            sycl_res.get_queue());

    oneapi::dpl::exclusive_scan(
        policy, begin, end, begin, static_cast<ValueT>(v), f);
  }

  return resources::EventProxy<resources::Sycl>(sycl_res);
}

/*!
 * \brief Inclusive out-of-place scan.
 */
template<typename ExecPolicy,
         typename Iter,
         typename OutIter,
         typename BinFn>
RAJA_INLINE concepts::enable_if_t<
    resources::EventProxy<resources::Sycl>,
    type_traits::is_sycl_policy<ExecPolicy>>
inclusive(resources::Sycl sycl_res,
          const ExecPolicy&,
          Iter begin,
          Iter end,
          OutIter out,
          BinFn f)
{
  using InputT = typename std::iterator_traits<Iter>::value_type;
  using ValueT = typename std::iterator_traits<OutIter>::value_type;

  if (begin != end)
  {
    auto policy =
        oneapi::dpl::execution::make_device_policy(
            sycl_res.get_queue());

    if constexpr (std::is_same_v<InputT, ValueT>)
    {
      oneapi::dpl::inclusive_scan(policy, begin, end, out, f);
    }
    else
    {
      // Accumulate using the output value type, consistent
      // with the RAJA sequential implementation.
      auto convert = [](const InputT& value) -> ValueT {
        return static_cast<ValueT>(value);
      };

      auto first =
          oneapi::dpl::make_transform_iterator(begin, convert);

      auto last = first + (end - begin);

      oneapi::dpl::inclusive_scan(policy, first, last, out, f);
    }
  }

  return resources::EventProxy<resources::Sycl>(sycl_res);
}

/*!
 * \brief Exclusive out-of-place scan.
 */
template<typename ExecPolicy,
         typename Iter,
         typename OutIter,
         typename BinFn,
         typename T>
RAJA_INLINE concepts::enable_if_t<
    resources::EventProxy<resources::Sycl>,
    type_traits::is_sycl_policy<ExecPolicy>>
exclusive(resources::Sycl sycl_res,
          const ExecPolicy&,
          Iter begin,
          Iter end,
          OutIter out,
          BinFn f,
          T v)
{
  using ValueT = typename std::iterator_traits<OutIter>::value_type;

  if (begin != end)
  {
    auto policy =
        oneapi::dpl::execution::make_device_policy(
            sycl_res.get_queue());

    // The initial value determines the accumulation type.
    oneapi::dpl::exclusive_scan(
        policy, begin, end, out, static_cast<ValueT>(v), f);
  }

  return resources::EventProxy<resources::Sycl>(sycl_res);
}

}  // namespace scan
}  // namespace impl
}  // namespace RAJA

#endif  // RAJA_SYCL_ACTIVE

#endif  // RAJA_scan_sycl_HPP
