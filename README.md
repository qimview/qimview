# Description
_qimview_ (qt-based image view) is a set of classes that are designed to visualize and compare images. 
It uses Python as the main language, and include some code in C++ or OpenGL shading language.
Main features are:
* **image reader**: read type image format (like jpeg and png) and also raw image format (bayer images)
* **image cache**: save image reading/uncompressing time by loading previously read image into a buffer
* **image viewer**: different image viewers are available
  * QT based without OpenGL
  * OpenGL based 
* image viewer can have many **features**:
  * zomm/pan
  * display cursor and image information
  * display histogram
* **multiple image viewer** to compare a set of images
* **video player** with multiple video comparison and synchronization
  * Timeline hover shows a background-precomputed preview, then a frame at the
    pointed position after 700 ms of stillness.
    Set `timeline_preview_count` under `[VIDEOPLAYER]` in `~/.qimview.cfg`
    to change the number of cached previews (default 10). Set it to 0 to disable
    precomputation, or 1 to cache the middle of the video.
  * Optional audio waveform timeline loads progressively using the native FFmpeg decoder.
    Its orange curve shows heuristic transient strength, not a ball-hit probability.
    Click or drag the waveform to seek, and hover to see video previews.
    Rebuild the `decode_video_py` extension after updating its C++ sources.
* image **filters** can be applied:
  * black/white level
  * saturation
  * white balance

