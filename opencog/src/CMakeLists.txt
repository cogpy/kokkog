# OpenCog Core headers - header-only library
set(HEADERS
  Kokkos_OpenCog.hpp
  Kokkos_OpenCog_Core.hpp  
  Kokkos_OpenCog_Memory.hpp
  Kokkos_OpenCog_Algorithms.hpp
)

# Create interface library for OpenCog integration
add_library(kokkosopencog INTERFACE)
target_include_directories(kokkosopencog 
  INTERFACE 
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<INSTALL_INTERFACE:${KOKKOS_HEADER_DIR}>
)

# Link to core Kokkos libraries
target_link_libraries(kokkosopencog INTERFACE kokkoscore)

# Install headers
install(FILES ${HEADERS} 
        DESTINATION ${KOKKOS_HEADER_DIR})

kokkos_internal_add_library_install(kokkosopencog)