#pragma once

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <cudaGL.h>
#include <cstdint>
#include <string>

class CudaGLInterop {
public:
    CudaGLInterop() = default;
    ~CudaGLInterop();

    CudaGLInterop(const CudaGLInterop&) = delete;
    CudaGLInterop& operator=(const CudaGLInterop&) = delete;

    int initialize();
    int deviceIndex() const { return _device_index; }
    void makeCurrent();
    void upload(uintptr_t y_address, uintptr_t uv_address,
                int y_pitch, int uv_pitch, int width, int height,
                int bytes_per_sample, unsigned int y_texture,
                unsigned int uv_texture);
    void releaseTextures();
    void close();

private:
#ifdef _WIN32
    HMODULE _driver = nullptr;
#else
    void* _driver = nullptr;
#endif
    CUcontext _context = nullptr;
    CUdevice _device = 0;
    int _device_index = -1;
    CUgraphicsResource _y_resource = nullptr;
    CUgraphicsResource _uv_resource = nullptr;
    unsigned int _y_texture = 0;
    unsigned int _uv_texture = 0;

    CUresult (CUDAAPI *_cuInit)(unsigned int) = nullptr;
    CUresult (CUDAAPI *_cuGetErrorString)(CUresult, const char**) = nullptr;
    CUresult (CUDAAPI *_cuGLGetDevices)(unsigned int*, CUdevice*, unsigned int, CUGLDeviceList) = nullptr;
    CUresult (CUDAAPI *_cuGLCtxCreate)(CUcontext*, unsigned int, CUdevice) = nullptr;
    CUresult (CUDAAPI *_cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (CUDAAPI *_cuCtxDestroy)(CUcontext) = nullptr;
    CUresult (CUDAAPI *_cuGraphicsGLRegisterImage)(CUgraphicsResource*, unsigned int, unsigned int, unsigned int) = nullptr;
    CUresult (CUDAAPI *_cuGraphicsUnregisterResource)(CUgraphicsResource) = nullptr;
    CUresult (CUDAAPI *_cuGraphicsMapResources)(unsigned int, CUgraphicsResource*, CUstream) = nullptr;
    CUresult (CUDAAPI *_cuGraphicsUnmapResources)(unsigned int, CUgraphicsResource*, CUstream) = nullptr;
    CUresult (CUDAAPI *_cuGraphicsSubResourceGetMappedArray)(CUarray*, CUgraphicsResource, unsigned int, unsigned int) = nullptr;
    CUresult (CUDAAPI *_cuMemcpy2D)(const CUDA_MEMCPY2D*) = nullptr;

    void loadDriver();
    void loadFunctions();
    std::string errorString(CUresult error) const;
    void check(CUresult result, const char* operation) const;
    void registerTextures(unsigned int y_texture, unsigned int uv_texture);
};