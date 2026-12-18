###############################################################################
# Copyright (c) Lawrence Livermore National Security, LLC and other
# RAJA Project Developers. See top-level LICENSE and COPYRIGHT
# files for dates and other details. No copyright assignment is required
# to contribute to RAJA.
#
# SPDX-License-Identifier: (BSD-3-Clause)
###############################################################################

foreach(_raja_cuda_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
  if(_raja_cuda_arch MATCHES "^([0-9]+)")
    if(CMAKE_MATCH_1 LESS 70)
      message(FATAL_ERROR "RAJA requires CUDA architecture 70 or higher; got '${_raja_cuda_arch}'.")
    endif()
  endif()
endforeach()
