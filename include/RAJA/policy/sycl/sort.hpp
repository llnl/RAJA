/*!
******************************************************************************
*
* \file
*
* \brief Header file providing RAJA SYCL sort implementations.
*
******************************************************************************
*/

//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) 2016-24, Lawrence Livermore National Security, LLC
// and RAJA project contributors. See the RAJA/LICENSE file for details.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#ifndef RAJA_sort_sycl_HPP
#define RAJA_sort_sycl_HPP

#include "RAJA/config.hpp"

#if defined(RAJA_ENABLE_SYCL)

#include <oneapi/dpl/execution>
#include <oneapi/dpl/algorithm>

#include "RAJA/util/macros.hpp"
#include "RAJA/util/concepts.hpp"
#include "RAJA/pattern/detail/algorithm.hpp"

namespace RAJA
{
namespace impl
{
namespace sort
{

/*!
 * \brief Sort given range using comparison function.
 */
template<typename ExecPolicy, typename Iter, typename Compare>
concepts::enable_if_t<resources::EventProxy<resources::Sycl>,
                      type_traits::is_sycl_policy<ExecPolicy>>
unstable(resources::Sycl sycl_res,
         const ExecPolicy&,
         Iter begin,
         Iter end,
         Compare comp)
{
  if (end - begin > 1)
  {
    auto policy =
        oneapi::dpl::execution::make_device_policy(
            sycl_res.get_queue());

    oneapi::dpl::sort(policy, begin, end, comp);
  }

  return camp::resources::EventProxy<camp::resources::Sycl>(sycl_res);
}

/*!
 * \brief Stable sort given range using comparison function.
 */
template<typename ExecPolicy, typename Iter, typename Compare>
concepts::enable_if_t<resources::EventProxy<resources::Sycl>,
                      type_traits::is_sycl_policy<ExecPolicy>>
stable(resources::Sycl sycl_res,
       const ExecPolicy&,
       Iter begin,
       Iter end,
       Compare comp)
{
  if (end - begin > 1)
  {
    auto policy =
        oneapi::dpl::execution::make_device_policy(
            sycl_res.get_queue());

    oneapi::dpl::stable_sort(policy, begin, end, comp);
  }

  return camp::resources::EventProxy<camp::resources::Sycl>(sycl_res);
}

/*!
 * \brief Sort given range of pairs using comparison function on keys.
 */
template<typename ExecPolicy,
         typename KeyIter,
         typename ValIter,
         typename Compare>
concepts::enable_if_t<resources::EventProxy<resources::Sycl>,
                      type_traits::is_sycl_policy<ExecPolicy>>
unstable_pairs(resources::Sycl sycl_res,
               const ExecPolicy&,
               KeyIter keys_begin,
               KeyIter keys_end,
               ValIter vals_begin,
               Compare comp)
{
  if (keys_end - keys_begin > 1)
  {
    auto policy =
        oneapi::dpl::execution::make_device_policy(
            sycl_res.get_queue());

    oneapi::dpl::sort_by_key(policy,
                            keys_begin,
                            keys_end,
                            vals_begin,
                            comp);
  }

  return camp::resources::EventProxy<camp::resources::Sycl>(sycl_res);
}

/*!
 * \brief Stable sort given range of pairs using comparison function on keys.
 */
template<typename ExecPolicy,
         typename KeyIter,
         typename ValIter,
         typename Compare>
concepts::enable_if_t<resources::EventProxy<resources::Sycl>,
                      type_traits::is_sycl_policy<ExecPolicy>>
stable_pairs(resources::Sycl sycl_res,
             const ExecPolicy&,
             KeyIter keys_begin,
             KeyIter keys_end,
             ValIter vals_begin,
             Compare comp)
{
  if (keys_end - keys_begin > 1)
  {
    auto policy =
        oneapi::dpl::execution::make_device_policy(
            sycl_res.get_queue());

    oneapi::dpl::stable_sort_by_key(policy,
                                   keys_begin,
                                   keys_end,
                                   vals_begin,
                                   comp);
  }

  return camp::resources::EventProxy<camp::resources::Sycl>(sycl_res);
}

}  // namespace sort
}  // namespace impl
}  // namespace RAJA

#endif  // RAJA_ENABLE_SYCL

#endif  // RAJA_sort_sycl_HPP
 
