###############################################################################
# Copyright (c) Lawrence Livermore National Security, LLC and other
# RAJA Project Developers. See top-level LICENSE and COPYRIGHT
# files for dates and other details. No copyright assignment is required
# to contribute to RAJA.
#
# SPDX-License-Identifier: (BSD-3-Clause)
###############################################################################

if(NOT RAJA_ENABLE_CLANG_CUDA)
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    message(FATAL_ERROR "RAJA requires CMAKE_CUDA_ARCHITECTURES to specify sm_70 or higher.")
  endif()
  foreach(_raja_cuda_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    # CMake resolves 'native' at build time, so its value cannot be checked here.
    if(_raja_cuda_arch STREQUAL "native")
      continue()
    endif()
    if(NOT _raja_cuda_arch MATCHES "^([0-9]+)(-(real|virtual))?$")
      message(FATAL_ERROR "Cannot verify CUDA architecture '${_raja_cuda_arch}'. Set CMAKE_CUDA_ARCHITECTURES to 70 or higher (for example, 70 or 70-real).")
    endif()
    if(CMAKE_MATCH_1 LESS 70)
      message(FATAL_ERROR "RAJA requires CUDA architecture sm_70 or higher; got '${_raja_cuda_arch}'.")
    endif()
  endforeach()
endif()
