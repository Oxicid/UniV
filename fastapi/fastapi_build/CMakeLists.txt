cmake_minimum_required(VERSION 3.10)
project(univ_fastapi)

set(CMAKE_CXX_STANDARD 23)

# set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)

set(BLENDER_ROOT ${CMAKE_SOURCE_DIR}/..)
set(BLENLIB ${BLENDER_ROOT}/source/blender/blenlib)
set(BMESH_DIR ${BLENDER_ROOT}/source/blender/bmesh)



if (WIN32)
	set(LIB_BY_OS_FOLDER ${BLENDER_ROOT}/lib/windows_x64)
	if (CMAKE_SYSTEM_PROCESSOR STREQUAL "ARM64")
		set(LIB_BY_OS_FOLDER ${BLENDER_ROOT}/lib/windows_arm64)
	endif()
elseif(UNIX)
	set(LIB_BY_OS_FOLDER ${BLENDER_ROOT}/lib/linux_x64)
else()
	set(LIB_BY_OS_FOLDER ${BLENDER_ROOT}/lib/macos_arm64)
endif()


add_library(univ_fastapi SHARED
	${CMAKE_SOURCE_DIR}/uversion/uversion.cc
	
	${CMAKE_SOURCE_DIR}/upython.cc
	${CMAKE_SOURCE_DIR}/utypes/umesh.cc
	${CMAKE_SOURCE_DIR}/utypes/bbox.cc
	${CMAKE_SOURCE_DIR}/utypes/island.cc
	${CMAKE_SOURCE_DIR}/utypes/ray.cc
	${CMAKE_SOURCE_DIR}/utypes/segment.cc
	${CMAKE_SOURCE_DIR}/utypes/solver.cc
	
	${CMAKE_SOURCE_DIR}/utils/bm_walk.cc
	${CMAKE_SOURCE_DIR}/utils/umath.cc
	${CMAKE_SOURCE_DIR}/utils/bm_tag.cc
	${CMAKE_SOURCE_DIR}/utils/ubm.cc
	${CMAKE_SOURCE_DIR}/utils/bm_iterable.cc


	
	${CMAKE_SOURCE_DIR}/mesh_extract/seams.cc
	${CMAKE_SOURCE_DIR}/mesh_extract/constraints.cc
	${CMAKE_SOURCE_DIR}/mesh_extract/flips.cc
	${CMAKE_SOURCE_DIR}/mesh_extract/padding.cc
	${CMAKE_SOURCE_DIR}/mesh_extract/non_sync_select.cc
	${CMAKE_SOURCE_DIR}/mesh_extract/stretch_area.cc
	
	
	${CMAKE_SOURCE_DIR}/override/customdata.cc
	${CMAKE_SOURCE_DIR}/override/attribute.cc
	${CMAKE_SOURCE_DIR}/override/bmesh_mesh.cc
	${CMAKE_SOURCE_DIR}/override/bmesh_operators.cc
	${CMAKE_SOURCE_DIR}/override/bmesh_construct.cc
	${CMAKE_SOURCE_DIR}/override/bmesh_interp.cc
	${CMAKE_SOURCE_DIR}/override/bmesh_mods.cc
	${CMAKE_SOURCE_DIR}/override/mesh_evaluate.cc

	###################
	# Min solver requirements
	${BLENDER_ROOT}/intern/eigen/intern/linear_solver.cc
	${BLENDER_ROOT}/source/blender/blenlib/intern/math_base_inline.cc
	###################
	

	${BLENDER_ROOT}/intern/eigen/intern/eigenvalues.cc
	${BLENDER_ROOT}/intern/eigen/intern/svd.cc
	${BLENDER_ROOT}/intern/eigen/intern/matrix.cc


	${BLENDER_ROOT}/intern/guardedalloc/intern/mallocn.cc
	${BLENDER_ROOT}/intern/guardedalloc/intern/mallocn_lockfree_impl.cc
	${BLENDER_ROOT}/intern/guardedalloc/intern/leak_detector.cc
	
	${BLENDER_ROOT}/intern/guardedalloc/intern/mallocn_guarded_impl.cc
	${BLENDER_ROOT}/intern/guardedalloc/intern/memory_usage.cc
	
	${BLENDER_ROOT}/intern/utfconv/utfconv.cc
	
	${BLENDER_ROOT}/extern/wcwidth/wcwidth.c
	
	${BMESH_DIR}/intern/bmesh_core.cc
	${BMESH_DIR}/intern/bmesh_query.cc
	${BMESH_DIR}/intern/bmesh_query_uv.cc
	${BMESH_DIR}/intern/bmesh_iterators.cc
	${BMESH_DIR}/intern/bmesh_marking.cc
	${BMESH_DIR}/intern/bmesh_polygon.cc
	${BMESH_DIR}/intern/bmesh_structure.cc
	${BMESH_DIR}/tools/bmesh_beautify.cc
	
	
	${BLENLIB}/intern/BLI_assert.cc
	
    ${BLENLIB}/intern/polyfill_2d.cc
    ${BLENLIB}/intern/polyfill_2d_beautify.cc
	
	${BLENLIB}/intern/math_solvers.cc
	${BLENLIB}/intern/math_vector.cc
	${BLENLIB}/intern/math_rotation_c.cc
	${BLENLIB}/intern/math_matrix.cc
	${BLENLIB}/intern/math_matrix_c.cc
	${BLENLIB}/intern/math_geom.cc
	
	
	${BLENLIB}/intern/BLI_memarena.cc
	${BLENLIB}/intern/BLI_heap.cc
	${BLENLIB}/intern/BLI_mempool.cc
	
	
	${BLENLIB}/intern/BLI_linklist.cc
	${BLENLIB}/intern/BLI_ghash.cc
	${BLENLIB}/intern/BLI_ghash_utils.cc
	${BLENLIB}/intern/hash_mm2a.cc
	${BLENLIB}/intern/listbase.cc

	${BLENLIB}/intern/time.cc
	${BLENLIB}/intern/threads.cc
	${BLENLIB}/intern/lazy_threading.cc
	${BLENLIB}/intern/task_pool.cc
	${BLENLIB}/intern/task_range.cc
	${BLENLIB}/intern/task_scheduler.cc
	${BLENLIB}/intern/task_iterator.cc
)


target_sources(univ_fastapi PRIVATE
	$<$<CONFIG:Debug>:
		${BLENDER_ROOT}/intern/clog/clog.cc
		${BLENDER_ROOT}/intern/uriconvert/uri_convert.cc
		${BLENLIB}/intern/system.cc
		${BLENLIB}/intern/string.cc
		$<$<PLATFORM_ID:Windows>:
			${BLENLIB}/intern/system_win32.cc
		>
	>
)


set(INCLUDE_DIRS "")
if(WIN32)
    list(APPEND INCLUDE_DIRS ${BLENDER_ROOT}/lib/windows_x64/pthreads/include)
endif()

target_include_directories(univ_fastapi PRIVATE
	${BMESH_DIR}
	${INCLUDE_DIRS}
	${CMAKE_SOURCE_DIR}
	${CMAKE_SOURCE_DIR}/uversion
	${CMAKE_SOURCE_DIR}/override
	${CMAKE_SOURCE_DIR}/utypes
	${CMAKE_SOURCE_DIR}/mesh_extract
	# ${CMAKE_SOURCE_DIR}/utils
	
	# Min solver requirements
	${LIB_BY_OS_FOLDER}/eigen/include/eigen3
	${BLENDER_ROOT}/intern/eigen
	${BLENLIB}
	##########
	
	${BLENDER_ROOT}/intern/profile
	${BLENDER_ROOT}/source/blender/blenkernel
	
	${BLENDER_ROOT}/source/blender/makesdna
	${BLENDER_ROOT}/source/blender/memutil 
	${BLENDER_ROOT}/intern/guardedalloc
	${BLENDER_ROOT}/intern/guardedalloc/intern
	${BLENDER_ROOT}/intern/atomic
	
	debug ${BLENDER_ROOT}/intern/clog
	debug ${BLENDER_ROOT}/intern/uriconvert
	debug ${BLENDER_ROOT}/intern/utfconv
	${LIB_BY_OS_FOLDER}/fmt/include
    ${BLENDER_ROOT}/extern/wcwidth/include
)


target_link_libraries(univ_fastapi PRIVATE
	$<$<PLATFORM_ID:Windows>:
		${BLENDER_ROOT}/lib/windows_x64/pthreads/lib/pthreadVC3.lib
		$<$<CONFIG:Release>: 
			${LIB_BY_OS_FOLDER}/fmt/lib/fmt.lib
		>

		$<$<CONFIG:Debug>:
			${LIB_BY_OS_FOLDER}/fmt/lib/fmtd.lib
			Version.lib
			Comctl32.lib
			Dbghelp.lib
			Shlwapi.lib
		>
	>
	
	$<$<PLATFORM_ID:Linux>: 
		${LIB_BY_OS_FOLDER}/fmt/lib/libfmt.a
	>
	)


if(MSVC)
    target_compile_options(univ_fastapi PRIVATE
        /utf-8
		/MP        # Multiprocessing compilation
		/arch:AVX  # AVX support (SSE2, AVX, AVX2)
		/GR        #
		
		
		$<$<CONFIG:Debug>:
			/Od  # Turns off all optimizations in the program and speeds compilation.
			/Zi  # For debug symbols.
			/RTC1  # Runtime integer overflow check.
			/MDd  # Use debug library.
		>

        $<$<CONFIG:Release>:
			/O2  # max optimization
			/GL  # LTO (Whole Program Optimization)
			/fp:fast  # Fast float
			/Gy  # functions into separate sections (for the linker)
			/Gw  # data into separate sections
			/GF  # Eliminate Duplicate Strings
			/MD  # Use the multithread-specific and DLL-specific version of the runtime library. 
			/Ot  # optimization for speed (not size)
			/Oi  # intrinsic functions
		>
	)

    target_link_options(univ_fastapi PRIVATE
        $<$<CONFIG:Debug>:/DEBUG>

        $<$<CONFIG:Release>:
			/LTCG  # linker optimization (must be used with /GL)
			/OPT:REF  # remove unused code
			/OPT:ICF  # function deduplication
		>
    )
	
    # set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} /arch:AVX /fp:fast")
else()
    target_compile_options(univ_fastapi PRIVATE
        -fmerge-all-constants
        -funsigned-char

        $<$<CONFIG:Debug>:-O0>
        $<$<CONFIG:Debug>:-g>

        $<$<CONFIG:Release>:
			-O3   # max optimization
			-flto
			-mavx   # AVX support (SSE2, mavx, mavx2)
			-ffast-math
			-ffunction-sections
			-fdata-sections
		>
    )

    target_link_options(univ_fastapi PRIVATE
        $<$<CONFIG:Release>:-flto>
        $<$<CONFIG:Release>:-Wl,--gc-sections>
    )

endif()


if(MSVC)
	add_definitions(
		/D_USE_MATH_DEFINES
		/DNOMINMAX
	)
endif()

add_definitions(-DWITH_CLOG_PTHREADS)
remove_definitions(-DWITH_OPENCOLORIO)


if(MSVC)
	
	target_compile_options(univ_fastapi PRIVATE /wd4005)
	target_compile_options(univ_fastapi PRIVATE /wd4018)
	target_compile_options(univ_fastapi PRIVATE /wd4305)
	target_compile_options(univ_fastapi PRIVATE /wd4309)
	target_compile_options(univ_fastapi PRIVATE /wd4200)
	target_compile_options(univ_fastapi PRIVATE /wd4244)
	target_compile_options(univ_fastapi PRIVATE /wd4267)
	target_compile_options(univ_fastapi PRIVATE /wd4717)
	target_compile_options(univ_fastapi PRIVATE /wd4838)
	target_compile_options(univ_fastapi PRIVATE /wd4996)
else()
	target_compile_options(univ_fastapi PRIVATE -w)
	# target_compile_options(univ_fastapi PRIVATE -Wno-macro-redefined)
endif()


if(UNIX)
	target_compile_definitions(univ_fastapi PRIVATE HAVE_MALLOC_STATS_H)
endif()
