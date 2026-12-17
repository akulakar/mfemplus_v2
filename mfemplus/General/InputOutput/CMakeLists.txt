# ADIOS2 output (needs MFEM built with ADIOS2 and the adios2::adios2 target, found by the parent project or here).
if(NOT TARGET adios2::adios2)
  find_package(ADIOS2 QUIET)
endif()

if(TARGET adios2::adios2)
  add_library(io
              adios2_writer.cpp
  )

  add_library(mfemplus::io ALIAS io)

  # Headers and sources live together; the include root is the repository root, so users write
  # #include "mfemplus/General/InputOutput/adios2_writer.hpp"
  target_include_directories(io
      PUBLIC ${PROJECT_SOURCE_DIR}
  )

  target_compile_features(io PUBLIC cxx_std_17)

  target_link_libraries(io PUBLIC
      mfem
      MPI::MPI_CXX
      adios2::adios2
  )
else()
  message(STATUS "mfemplus: ADIOS2 not found, mfemplus::io (ADIOS2Writer) is not built")
endif()
