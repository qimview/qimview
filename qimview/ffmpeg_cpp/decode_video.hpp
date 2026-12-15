
#pragma once

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <inttypes.h>
#include <libavutil/pixdesc.h>
#include <libavutil/hwcontext.h>
#include <libavutil/opt.h>
#include <libavutil/avassert.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixfmt.h>
#include <libswresample/swresample.h>
#ifdef QIMVIEW_ENABLE_CUDA_GL_INTEROP
#include <libavutil/hwcontext_cuda.h>
#endif
}

#ifdef __APPLE__
#include <CoreVideo/CVPixelBuffer.h>
#include <IOSurface/IOSurface.h>
#endif

#include <iostream>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <vector>
#include <tuple>
#include <array>
#include <utility>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>
#include <atomic>
#include <memory>

namespace py = pybind11;

namespace AV
{

  //-----------------------------------------------------------------------------------------------
  class AVException : public std::exception {
  public:
    AVException(const char* msg);
    AVException(const std::string& msg);
    const char * what() const noexcept;
  private:
    std::string _message;
  };

  std::string averror2str(int averror);

  //-----------------------------------------------------------------------------------------------
  class Packet
  {
  public:
    Packet();
    ~Packet();
    void unRef();
    AVPacket* get() { return _packet;  }
  private:
    AVPacket* _packet;
  };

  //-----------------------------------------------------------------------------------------------
  class FormatContext
  {
  public:
    FormatContext(const char* filename=nullptr);
    ~FormatContext();
    AVFormatContext*  get()    { return _format_ctx; }
    AVFormatContext** getPtr() { return &_format_ctx; }
    bool fileOpened() const    { return _file_opened; }

    void openFile(const char* filename);
    void closeFile();
    int findFirstValidVideoStream();
    int getStreamIndex(const int& video_stream_index);
    AVCodecParameters* getCodecParams(const int& stream_index);
    const AVCodec* findDecoder(const int& stream_index);
    void findStreamInfo();
    int findBestVideoStream(const AVCodec** codec);
    int readVideoFrame(AVPacket* pkt, int video_stream_index);
    int readPacket(AVPacket* pkt);
  private:
    AVFormatContext* _format_ctx;
    bool             _file_opened;
  };

  //-----------------------------------------------------------------------------------------------
  class CodecContext
  {
  public:
    CodecContext();
    CodecContext(const AVCodec* codec);
    ~CodecContext();
    void alloc(const AVCodec* codec);
    AVCodecContext* get() { return _codec_ctx; }
    int initFromParam(const AVCodecParameters* params);
    void setThreading( int count=8, int type = FF_THREAD_FRAME);
    int initHw(const enum AVHWDeviceType type, const char* device = nullptr,
           bool use_current_context = false);
    void open(const AVCodec* codec, AVDictionary** options=nullptr);
    std::pair<int,int> receiveFrame(const AVPacket* pkt, AVFrame* frame, bool send_packet=true);

  private:
    AVCodecContext* _codec_ctx;
  };

  //-----------------------------------------------------------------------------------------------
  class Frame
  {
  public:
    Frame();
    ~Frame();
    AVFrame* get() { 
        return _frame; 
    }
    uint64_t pts() { 
        // std::cout << "pts: " << _frame->pts << "  vs ";
        // std::cout << "best effort_timestamp: " << _frame->best_effort_timestamp <<  std::endl;
        // //std::cout << "pkt_dts: " << _frame->pkt_dts <<  std::endl;
        return _frame->pts; 
    }

    uint64_t best_effort_timestamp() { 
        return  _frame->best_effort_timestamp; 
    }

    int getFlags()
    {
        return _frame->flags;
    }
    void setFlags(const int& flags)
    {
        _frame->flags = flags;
    }

    bool key_frame()
    {
        return _frame->flags & AV_FRAME_FLAG_KEY;
    }

    bool interlaced_frame()
    {
        return _frame->flags & AV_FRAME_FLAG_KEY;
    }

    AVPixelFormat getFormat() { return (AVPixelFormat) _frame->format;  }

    AVPixelFormat getSoftwareFormat() const {
      if (_frame->hw_frames_ctx == nullptr)
        return (AVPixelFormat)_frame->format;
      auto* hw_frames = reinterpret_cast<AVHWFramesContext*>(_frame->hw_frames_ctx->data);
      return hw_frames != nullptr ? hw_frames->sw_format : (AVPixelFormat)_frame->format;
    }

    uintptr_t getDataAddress(const int& channel) const;
    std::unique_ptr<Frame> clone() const;

    std::vector<int> getLinesizeAll() const {
      std::vector<int> res;
      int pos = 0;
      while ((_frame->linesize[pos] != 0) && (pos < AV_NUM_DATA_POINTERS))
      {
        res.push_back(_frame->linesize[pos]);
        pos++;
      }
      return res;
    }

    int getLinesize( const int& pos) const {
        return _frame->linesize[pos];
    }

    std::tuple<int, int> getShape() const {
      return std::tuple<int, int>(_frame->height, _frame->width);
    }
    /**
      if the current frame is of hw_pix_format, convert it to CPU frame in the cpu_frame argument variable
      return the converted or initial frame pointer
    */
    Frame*   gpu2Cpu(const AVPixelFormat& hw_pix_fmt, Frame* cpu_frame);
    /**
      Returns python memoryview from the frame data
      currently only the Y channel
    */
    py::object getData(const int& channel, const int& height, const int& width,  bool verbose=false);

#ifdef __APPLE__
    /**
      Returns the IOSurface handle (as uintptr_t) backing the CVPixelBuffer
      in frame->data[3] when the format is AV_PIX_FMT_VIDEOTOOLBOX.
      Returns 0 if no IOSurface is available.
    */
    uintptr_t getIOSurface() {
        CVPixelBufferRef pixbuf = (CVPixelBufferRef)_frame->data[3];
        if (!pixbuf) return 0;
        IOSurfaceRef surface = CVPixelBufferGetIOSurface(pixbuf);
        return (uintptr_t)surface;
    }

    /**
      Returns (width, height) of the given plane inside the CVPixelBuffer.
    */
    std::pair<int,int> getIOSurfacePlaneSize(int plane) {
        CVPixelBufferRef pixbuf = (CVPixelBufferRef)_frame->data[3];
        if (!pixbuf) return {0, 0};
        return {(int)CVPixelBufferGetWidthOfPlane(pixbuf, plane),
                (int)CVPixelBufferGetHeightOfPlane(pixbuf, plane)};
    }

    OSType getCVPixelBufferFormat() {
      CVPixelBufferRef pixbuf = (CVPixelBufferRef)_frame->data[3];
      if (!pixbuf) return 0;
      return CVPixelBufferGetPixelFormatType(pixbuf);
    }
    
#endif

  private:
    AVFrame* _frame;
  };

} // end namespace AV

#define CHECK_RETURN(condition, message, returnvalue) if(!(condition)) { fprintf(stderr, message); return returnvalue; }


//-------------------------------------------------------------------------------------------------
// decode HW
//-------------------------------------------------------------------------------------------------

//
// Add AV::HW namespace
//
namespace AV {
  namespace HW {

    // TODO: Check if this callback is really needed
    AVPixelFormat get_hw_format(AVCodecContext *ctx, const enum AVPixelFormat *pix_fmts, 
    const enum AVPixelFormat& pixel_format);

    std::vector<AVHWDeviceType> get_device_type(const char* device_type_name);

    std::vector<AVHWDeviceType> get_device_types();

    std::vector<std::string> get_device_type_names();

    const AVCodecHWConfig* get_codec_hwconfig(const AVCodec *codec, const AVHWDeviceType & device_type);
  }
}

namespace AV {
  class VideoDecoder
  {
  public:
    VideoDecoder( const int nb_frames = 8): 
      _stream_index(-1), 
      _video_stream_index(-1),
      _audio_stream_index(-1),
      _framenum(0),
      _current_frame_idx(0),
      _current_frame(nullptr),
      _audio_frame(nullptr),
      _swr_ctx(nullptr),
      _audio_enabled(false),
      _has_audio(false),
      _audio_sample_rate(48000),
      _audio_channels(2),
      _audio_next_sample(0),
      _audio_discard_before_sample(0),
      _audio_queue_bytes(0)
    /*
      VideoDecoder constructor
      Its hold a given number of pre-allocated frames, used like a circular buffer
    */
    {
        if (nb_frames <= 0) {
            std::cout << "VideoDecoder constructor, invalid parameter nb_frames=" << nb_frames << " setting value to 2" << std::endl;
            _init_frames(2);
        }
        else {
            _init_frames(nb_frames);
        }
    }

    ~VideoDecoder()
    {
        _delete_frames();
      if (_audio_frame != nullptr)
        av_frame_free(&_audio_frame);
      if (_swr_ctx != nullptr)
        swr_free(&_swr_ctx);
    }

    bool check_hw_device(const char* device_type_name, const AVCodec *codec,
               bool use_cuda_current_context = false,
               int cuda_device_index = -1);
    bool open(  const char* filename, const char* device_type_name = nullptr, 
                const int& video_stream_index=-1, const int& num_threads = 4,
                const std::string&  thread_type = "FRAME",
                bool enable_audio = true,
                bool use_cuda_current_context = false,
                int cuda_device_index = -1);
    bool seek(int64_t timestamp);
    bool seek_file(int64_t timestamp);
    int  nextFrame(bool convert=true);
    int  frameNumber() { return _framenum; }

    int get_nb_frames() { return _nb_frames; }

    AV::Frame* getFrame() const;
    std::unique_ptr<AV::Frame> getFrameCopy() const;

    AVStream* getStream( int idx=-1)
    { 
      idx = std::min(idx,(int)_format_ctx.get()->nb_streams-1);
      return _format_ctx.get()->streams[((idx<0)?_stream_index:idx)]; 
    }

    AVFormatContext* getFormatContext()
    {
      return _format_ctx.get();
    }

    bool useHw() const { return this->_use_hw; }
    bool hasAudio() const { return _has_audio; }
    bool audioEnabled() const { return _audio_enabled; }
    void setAudioEnabled(bool enabled);
    void setAudioPosition(double seconds);
    void clearAudioData();
    py::bytes readAudioData(int max_bytes);
    int audioSampleRate() const { return _audio_sample_rate; }
    int audioChannels() const { return _audio_channels; }

    // TODO: check if we can avoid hw_pix_fmt to be static!
    static AVPixelFormat hw_pix_fmt;

    AV::CodecContext& get_codec_ctx()
    {
        return this->_codec_ctx;
    }

  private:
    struct AudioChunk
    {
      std::vector<uint8_t> data;
      int64_t start_sample;
      size_t offset_bytes;
    };

    std::string       _filename;
    AV::FormatContext _format_ctx;
    AV::CodecContext  _codec_ctx;
    AV::CodecContext  _audio_codec_ctx;
    int               _video_stream_index; // Index among videos streams
    int               _stream_index;       // Index of the video stream among all streams
    int               _audio_stream_index;
    // Use an array of frames to feed the Frame Buffer without memory overlap issues
    int               _nb_frames;
    std::vector<AV::Frame*> _frames;
    bool              _use_hw;
    bool              _use_cuda_current_context = false;
    int               _cuda_device_index = -1;
    AV::Frame         _gpu_frame;
    int               _current_frame_idx;
    AV::Packet        _packet;
    int               _framenum;
    AV::Frame*        _current_frame;
    AVFrame*          _audio_frame;
    SwrContext*       _swr_ctx;
    std::atomic<bool> _audio_enabled;
    bool              _has_audio;
    int               _audio_sample_rate;
    int               _audio_channels;
    AVRational        _audio_time_base{0, 1};
    int64_t           _audio_next_sample;
    int64_t           _audio_discard_before_sample;
    size_t            _audio_queue_bytes;
    std::deque<AudioChunk> _audio_queue;
    std::mutex        _audio_mutex;
    const size_t      _max_audio_queue_bytes = 768000;

    void _decodeAudioPacket(const AVPacket* packet);
    void _queueAudioFrame(int64_t fallback_pts);
    void _clearAudioQueue();

    void _init_frames(const int nb_frames)
    {
      _nb_frames = nb_frames;
      _frames.resize(_nb_frames);
      for(auto &fptr: _frames)
        fptr = new AV::Frame(); 
    }

    void _delete_frames()
    {
      for(auto &fptr: _frames)
        delete fptr;
      _frames.clear(); 
    }
  };

  bool load_frames( const char* filename,
                    const char* device_type_name = nullptr, 
                    int nb_frames = 200);
}
