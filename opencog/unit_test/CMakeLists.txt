kokkos_include_directories(${CMAKE_CURRENT_BINARY_DIR})
kokkos_include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../src)

if(Kokkos_ENABLE_TESTS)
  # OpenCog unit tests
  
  kokkos_add_executable_and_test(
    KokkosOpenCog_UnitTest_AtomSpace
    SOURCES TestAtomSpace.cpp
  )
  
  kokkos_add_executable_and_test(
    KokkosOpenCog_UnitTest_Memory
    SOURCES TestMemory.cpp  
  )
  
  kokkos_add_executable_and_test(
    KokkosOpenCog_UnitTest_Algorithms
    SOURCES TestAlgorithms.cpp
  )
  
  kokkos_add_executable_and_test(
    KokkosOpenCog_UnitTest_Integration
    SOURCES TestIntegration.cpp
  )
  
endif()