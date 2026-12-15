
include(FetchContent)

cmake_minimum_required(VERSION 3.2...5.1)

set(CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

project(decode_video LANGUAGES CXX)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python COMPONENTS Interpreter Development)

# Install pybind11, which is a header only library
if(CMAKE_VERSION VERSION_LESS "3.2.0")
    SET(PYBIND11_TAG v2.13.1)
else()
    SET(PYBIND11_TAG v3.1)
endif()

FetchContent_Declare(pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG ${PYBIND11_TAG})
FetchContent_MakeAvailable(pybind11)

MESSAGE(" pybind11_SOURCE_DIR ${pybind11_SOURCE_DIR} pybind11_BINARY_DIR ${pybind11_BINARY_DIR}")

# TODO: Check if there is a way to avoid this condition
IF (LINUX)
    find_package(FFMPEG COMPONENTS avcodec avformat avutil swresample)
else (LINUX)
    find_package(FFMPEG COMPONENTS avcodec avformat avdevice avfilter avutil swresample)
endif (LINUX)

if(FFMPEG_FOUND)
#  FFMPEG_INCLUDE_DIRS  - Include directory necessary for using the required components headers.
#  FFMPEG_LIBRARIES     - Link these to use the required ffmpeg components.
#  FFMPEG_DEFINITIONS   - Compiler switches required for using the required ffmpeg components.
    message("FFMPEG_INCLUDE_DIRS = ${FFMPEG_INCLUDE_DIRS} ")
    message("FFMPEG_LIBRARIES = ${FFMPEG_LIBRARIES} ")
    message("FFMPEG_DEFINITIONS = ${FFMPEG_DEFINITIONS} ")

    include_directories(${FFMPEG_INCLUDE_DIRS})
else()
    message(FATAL_ERROR "FFMPEG not found")
endif()

option(QIMVIEW_ENABLE_CUDA_GL_INTEROP
    "Enable CUDA/OpenGL interop headers for the video player"
    OFF)

if(QIMVIEW_ENABLE_CUDA_GL_INTEROP)
    find_path(QIMVIEW_CUDA_INCLUDE_DIR cudaGL.h
        HINTS
            "$ENV{CUDA_PATH}/include"
            "$ENV{CUDA_HOME}/include"
            "$ENV{CUDA_ROOT}/include"
            "$ENV{FFMPEG_ROOT}/include"
            "/usr/local/cuda/include")

    if(NOT QIMVIEW_CUDA_INCLUDE_DIR)
        set(_cuda_cudart_version "12.8.57")
        if(WIN32)
            set(_cuda_cudart_platform "windows-x86_64")
            set(_cuda_cudart_extension "zip")
            set(_cuda_cudart_sha256 "2c7aa62a195d79229d4381c8bd0174a30502cf3d8124c6e94ee50a7fc8a1e9f4")
        elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
            set(_cuda_cudart_platform "linux-x86_64")
            set(_cuda_cudart_extension "tar.xz")
            set(_cuda_cudart_sha256 "5bd3ac35ea8e8ab880e595d5054ee373abf6d9e53dcb8cef0a5c75358dbc0ae2")
        elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
            set(_cuda_cudart_platform "linux-aarch64")
            set(_cuda_cudart_extension "tar.xz")
            set(_cuda_cudart_sha256 "45a6f64522329448d75e9c6adcd625994fe85f6aff9befe0dd43468aa65cb00a")
        else()
            message(FATAL_ERROR "CUDA/OpenGL interop headers are not configured for this platform")
        endif()

        set(_cuda_cudart_archive_name
            "cuda_cudart-${_cuda_cudart_platform}-${_cuda_cudart_version}-archive")
        set(_cuda_cudart_root "${CMAKE_BINARY_DIR}/_deps/cuda_cudart-${_cuda_cudart_version}")
        set(_cuda_cudart_archive
            "${_cuda_cudart_root}/${_cuda_cudart_archive_name}.${_cuda_cudart_extension}")
        set(_cuda_cudart_include_dir "${_cuda_cudart_root}/${_cuda_cudart_archive_name}/include")
        file(MAKE_DIRECTORY "${_cuda_cudart_root}")

        if(NOT EXISTS "${_cuda_cudart_include_dir}/cudaGL.h")
            set(_cuda_cudart_url
                "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/${_cuda_cudart_platform}/${_cuda_cudart_archive_name}.${_cuda_cudart_extension}")
            file(DOWNLOAD "${_cuda_cudart_url}" "${_cuda_cudart_archive}"
                EXPECTED_HASH "SHA256=${_cuda_cudart_sha256}"
                TLS_VERIFY ON
                STATUS _cuda_cudart_download_status
                SHOW_PROGRESS)
            list(GET _cuda_cudart_download_status 0 _cuda_cudart_download_code)
            if(NOT _cuda_cudart_download_code EQUAL 0)
                file(REMOVE "${_cuda_cudart_archive}")
                message(FATAL_ERROR
                    "Failed to download the pinned CUDA headers: ${_cuda_cudart_download_status}")
            endif()
            file(ARCHIVE_EXTRACT INPUT "${_cuda_cudart_archive}"
                DESTINATION "${_cuda_cudart_root}"
                PATTERNS "*/include/*" "*/LICENSE")
        endif()

        if(NOT EXISTS "${_cuda_cudart_include_dir}/cudaGL.h")
            message(FATAL_ERROR "The downloaded CUDA archive did not contain cudaGL.h")
        endif()
        set(QIMVIEW_CUDA_INCLUDE_DIR "${_cuda_cudart_include_dir}")
        message(STATUS "Using downloaded CUDA ${_cuda_cudart_version} headers: ${QIMVIEW_CUDA_INCLUDE_DIR}")
    else()
        message(STATUS "Using CUDA headers: ${QIMVIEW_CUDA_INCLUDE_DIR}")
    endif()
endif()

list(APPEND CMAKE_BUILD_RPATH ${FFMPEG_ROOT}/lib)

add_library(decode_video_lib decode_video.cpp decode_video.hpp)
# MESSAGE(" Python libs ${Python_Development_FOUND} ${Python_LIBRARIES}")

target_include_directories(decode_video_lib PUBLIC ${pybind11_INCLUDE_DIRS})

if(QIMVIEW_ENABLE_CUDA_GL_INTEROP)
    find_package(OpenGL REQUIRED)
    target_include_directories(decode_video_lib PUBLIC "${QIMVIEW_CUDA_INCLUDE_DIR}")
    target_compile_definitions(decode_video_lib PUBLIC QIMVIEW_ENABLE_CUDA_GL_INTEROP=1)
    target_sources(decode_video_lib PRIVATE cuda_gl_interop.cpp cuda_gl_interop.hpp)
    target_link_libraries(decode_video_lib PUBLIC OpenGL::GL ${CMAKE_DL_LIBS})
endif()

target_link_libraries( decode_video_lib PUBLIC
        FFMPEG::avutil
        FFMPEG::avcodec
        FFMPEG::avformat
        FFMPEG::swresample
        pybind11::module
        ${Python_LIBRARIES}
)


add_executable(decode_video decode_video_main.cpp)

target_link_libraries(
        decode_video
        decode_video_lib
)

MESSAGE(" runtime dlls $<TARGET_RUNTIME_DLLS:decode_video>")
MESSAGE(" dir $<TARGET_FILE_DIR:decode_video>")

get_target_property( path FFMPEG::avutil IMPORTED_LOCATION)
MESSAGE(" ${path}")


#add_custom_command(TARGET decode_video POST_BUILD
#    COMMAND ${CMAKE_COMMAND} -E copy_if_different
#        
#        $<TARGET_FILE_DIR:decode_video>)

# pybind11 method:
pybind11_add_module(decode_video_py SHARED decode_video.pybind.cpp)

target_link_libraries(
        decode_video_py PRIVATE  pybind11::module 
        decode_video_lib
)

if(APPLE)
    target_link_libraries(decode_video_py PRIVATE
        "-framework CoreVideo"
        "-framework IOSurface"
    )
endif()

install(TARGETS decode_video_py DESTINATION .)
