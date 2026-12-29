#----------------------------------------------------------------
# Generated CMake target import file for configuration "RelWithDebInfo".
#----------------------------------------------------------------

# Commands may need to know the format version.
set(CMAKE_IMPORT_FILE_VERSION 1)

# Import target "spu::spu-shared-lib" for configuration "RelWithDebInfo"
set_property(TARGET spu::spu-shared-lib APPEND PROPERTY IMPORTED_CONFIGURATIONS RELWITHDEBINFO)
set_target_properties(spu::spu-shared-lib PROPERTIES
  IMPORTED_LOCATION_RELWITHDEBINFO "${_IMPORT_PREFIX}/lib/libstreampu.so"
  IMPORTED_SONAME_RELWITHDEBINFO "libstreampu.so"
  )

list(APPEND _cmake_import_check_targets spu::spu-shared-lib )
list(APPEND _cmake_import_check_files_for_spu::spu-shared-lib "${_IMPORT_PREFIX}/lib/libstreampu.so" )

# Import target "spu::spu-static-lib" for configuration "RelWithDebInfo"
set_property(TARGET spu::spu-static-lib APPEND PROPERTY IMPORTED_CONFIGURATIONS RELWITHDEBINFO)
set_target_properties(spu::spu-static-lib PROPERTIES
  IMPORTED_LINK_INTERFACE_LANGUAGES_RELWITHDEBINFO "CUDA;CXX"
  IMPORTED_LOCATION_RELWITHDEBINFO "${_IMPORT_PREFIX}/lib/libstreampu.a"
  )

list(APPEND _cmake_import_check_targets spu::spu-static-lib )
list(APPEND _cmake_import_check_files_for_spu::spu-static-lib "${_IMPORT_PREFIX}/lib/libstreampu.a" )

# Commands beyond this point should not need to know the version.
set(CMAKE_IMPORT_FILE_VERSION)
