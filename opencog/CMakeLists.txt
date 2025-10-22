if(NOT Kokkos_INSTALL_TESTING)
  add_subdirectory(src)
endif()

# Add unit tests if enabled
kokkos_add_test_directories(unit_test)