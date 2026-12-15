#include "cuda_gl_interop.hpp"

#include <array>
#include <stdexcept>

#ifndef _WIN32
#include <dlfcn.h>
#endif

namespace {

template <typename Function>
Function load_symbol(
#ifdef _WIN32
    HMODULE library,
#else
    void* library,
#endif
    const char* name)
{
#ifdef _WIN32
    return reinterpret_cast<Function>(GetProcAddress(library, name));
#else
    return reinterpret_cast<Function>(dlsym(library, name));
#endif
}

} // namespace

CudaGLInterop::~CudaGLInterop()
{
    close();
}

void CudaGLInterop::loadDriver()
{
    if (_driver != nullptr)
        return;
#ifdef _WIN32
    _driver = LoadLibraryW(L"nvcuda.dll");
#else
    _driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
    if (_driver == nullptr)
        throw std::runtime_error("Unable to load the NVIDIA CUDA driver library");
}

void CudaGLInterop::loadFunctions()
{
    _cuInit = load_symbol<decltype(_cuInit)>(_driver, "cuInit");
    _cuGetErrorString = load_symbol<decltype(_cuGetErrorString)>(_driver, "cuGetErrorString");
    _cuGLGetDevices = load_symbol<decltype(_cuGLGetDevices)>(_driver, "cuGLGetDevices");
    _cuGLCtxCreate = load_symbol<decltype(_cuGLCtxCreate)>(_driver, "cuGLCtxCreate");
    _cuCtxSetCurrent = load_symbol<decltype(_cuCtxSetCurrent)>(_driver, "cuCtxSetCurrent");
    _cuCtxDestroy = load_symbol<decltype(_cuCtxDestroy)>(_driver, "cuCtxDestroy_v2");
    if (_cuCtxDestroy == nullptr)
        _cuCtxDestroy = load_symbol<decltype(_cuCtxDestroy)>(_driver, "cuCtxDestroy");
    _cuGraphicsGLRegisterImage = load_symbol<decltype(_cuGraphicsGLRegisterImage)>(_driver, "cuGraphicsGLRegisterImage");
    _cuGraphicsUnregisterResource = load_symbol<decltype(_cuGraphicsUnregisterResource)>(_driver, "cuGraphicsUnregisterResource");
    _cuGraphicsMapResources = load_symbol<decltype(_cuGraphicsMapResources)>(_driver, "cuGraphicsMapResources");
    _cuGraphicsUnmapResources = load_symbol<decltype(_cuGraphicsUnmapResources)>(_driver, "cuGraphicsUnmapResources");
    _cuGraphicsSubResourceGetMappedArray = load_symbol<decltype(_cuGraphicsSubResourceGetMappedArray)>(
        _driver, "cuGraphicsSubResourceGetMappedArray");
    _cuMemcpy2D = load_symbol<decltype(_cuMemcpy2D)>(_driver, "cuMemcpy2D_v2");

    if (_cuInit == nullptr || _cuGLGetDevices == nullptr || _cuGLCtxCreate == nullptr ||
        _cuCtxSetCurrent == nullptr || _cuCtxDestroy == nullptr ||
        _cuGraphicsGLRegisterImage == nullptr || _cuGraphicsUnregisterResource == nullptr ||
        _cuGraphicsMapResources == nullptr || _cuGraphicsUnmapResources == nullptr ||
        _cuGraphicsSubResourceGetMappedArray == nullptr || _cuMemcpy2D == nullptr)
        throw std::runtime_error("The installed NVIDIA driver lacks required CUDA/OpenGL interop functions");
}

std::string CudaGLInterop::errorString(CUresult error) const
{
    const char* message = nullptr;
    if (_cuGetErrorString != nullptr && _cuGetErrorString(error, &message) == CUDA_SUCCESS && message != nullptr)
        return message;
    return "CUDA error " + std::to_string(static_cast<int>(error));
}

void CudaGLInterop::check(CUresult result, const char* operation) const
{
    if (result != CUDA_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + errorString(result));
}

int CudaGLInterop::initialize()
{
    if (_context != nullptr)
        return _device_index;

    loadDriver();
    loadFunctions();
    check(_cuInit(0), "cuInit");

    std::array<CUdevice, 16> devices{};
    unsigned int count = 0;
    check(_cuGLGetDevices(&count, devices.data(), static_cast<unsigned int>(devices.size()),
                          CU_GL_DEVICE_LIST_CURRENT_FRAME), "cuGLGetDevices");
    if (count == 0)
        throw std::runtime_error("The current OpenGL context is not connected to an NVIDIA CUDA device");

    _device = devices[0];
    _device_index = static_cast<int>(_device);
    check(_cuGLCtxCreate(&_context, 0, _device), "cuGLCtxCreate");
    return _device_index;
}

void CudaGLInterop::makeCurrent()
{
    if (_context == nullptr)
        throw std::runtime_error("CUDA/OpenGL interop has not been initialized");
    check(_cuCtxSetCurrent(_context), "cuCtxSetCurrent");
}

void CudaGLInterop::registerTextures(unsigned int y_texture, unsigned int uv_texture)
{
    if (_y_resource != nullptr && _uv_resource != nullptr &&
        _y_texture == y_texture && _uv_texture == uv_texture)
        return;

    releaseTextures();
    check(_cuGraphicsGLRegisterImage(&_y_resource, y_texture, GL_TEXTURE_2D,
                                     CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD),
          "cuGraphicsGLRegisterImage(Y)");
    check(_cuGraphicsGLRegisterImage(&_uv_resource, uv_texture, GL_TEXTURE_2D,
                                     CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD),
          "cuGraphicsGLRegisterImage(UV)");
    _y_texture = y_texture;
    _uv_texture = uv_texture;
}

void CudaGLInterop::upload(uintptr_t y_address, uintptr_t uv_address,
                           int y_pitch, int uv_pitch, int width, int height,
                           int bytes_per_sample, unsigned int y_texture,
                           unsigned int uv_texture)
{
    if (width <= 0 || height <= 0 || (width & 1) != 0 || (height & 1) != 0)
        throw std::runtime_error("CUDA NV12/P010 upload requires positive even dimensions");
    if (y_address == 0 || uv_address == 0 || bytes_per_sample <= 0)
        throw std::runtime_error("CUDA frame planes are incomplete");

    makeCurrent();
    registerTextures(y_texture, uv_texture);

    CUgraphicsResource resources[] = {_y_resource, _uv_resource};
    check(_cuGraphicsMapResources(2, resources, nullptr), "cuGraphicsMapResources");
    try {
        CUarray y_array = nullptr;
        CUarray uv_array = nullptr;
        check(_cuGraphicsSubResourceGetMappedArray(&y_array, _y_resource, 0, 0),
              "cuGraphicsSubResourceGetMappedArray(Y)");
        check(_cuGraphicsSubResourceGetMappedArray(&uv_array, _uv_resource, 0, 0),
              "cuGraphicsSubResourceGetMappedArray(UV)");

        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
        copy.WidthInBytes = static_cast<size_t>(width) * bytes_per_sample;
        copy.srcPitch = static_cast<size_t>(y_pitch);
        copy.Height = static_cast<size_t>(height);
        copy.srcDevice = static_cast<CUdeviceptr>(y_address);
        copy.dstArray = y_array;
        check(_cuMemcpy2D(&copy), "cuMemcpy2D(Y)");

        copy.srcPitch = static_cast<size_t>(uv_pitch);
        copy.Height = static_cast<size_t>(height / 2);
        copy.srcDevice = static_cast<CUdeviceptr>(uv_address);
        copy.dstArray = uv_array;
        check(_cuMemcpy2D(&copy), "cuMemcpy2D(UV)");
    } catch (...) {
        _cuGraphicsUnmapResources(2, resources, nullptr);
        throw;
    }
    check(_cuGraphicsUnmapResources(2, resources, nullptr), "cuGraphicsUnmapResources");
}

void CudaGLInterop::releaseTextures()
{
    if (_context == nullptr)
        return;
    makeCurrent();
    if (_y_resource != nullptr) {
        check(_cuGraphicsUnregisterResource(_y_resource), "cuGraphicsUnregisterResource(Y)");
        _y_resource = nullptr;
    }
    if (_uv_resource != nullptr) {
        check(_cuGraphicsUnregisterResource(_uv_resource), "cuGraphicsUnregisterResource(UV)");
        _uv_resource = nullptr;
    }
    _y_texture = 0;
    _uv_texture = 0;
}

void CudaGLInterop::close()
{
    if (_context != nullptr) {
        try {
            releaseTextures();
            check(_cuCtxDestroy(_context), "cuCtxDestroy");
        } catch (...) {
        }
        _context = nullptr;
    }
#ifdef _WIN32
    if (_driver != nullptr)
        FreeLibrary(_driver);
#else
    if (_driver != nullptr)
        dlclose(_driver);
#endif
    _driver = nullptr;
}