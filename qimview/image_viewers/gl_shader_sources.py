import sys
from dataclasses import dataclass, fields

# Deal with compatibility with GLSL 1.2 
GLSL_VERSION = '120' if sys.platform=='darwin' else '330 core'
OUT = 'varying'       if GLSL_VERSION=='120' else 'out'
IN  = 'varying'       if GLSL_VERSION=='120' else 'in'
VERT_IN = 'attribute' if GLSL_VERSION=='120' else 'in' # Quick fix for 1.2

DECLARE_GLOBAL_COLOUR = ''                                 if GLSL_VERSION=='120' else 'out vec4 frag_colour;'
DECLARE_LOCAL_COLOUR  = 'vec3 colour;'
RETURN_COLOUR         = 'gl_FragColor=vec4(colour.xyz,1);' if GLSL_VERSION=='120' else 'frag_colour=vec4(colour.xyz,1);'
TEXTURE               = 'texture2D'                        if GLSL_VERSION=='120' else 'texture'

if GLSL_VERSION=='120':
    DECLARE_MODULO = """
        int mymod(int v, int m) {{
            return v - m*int(v/m);
        }}
    """
else:
    DECLARE_MODULO = """
        int mymod(int v, int m) {{
            return v%m;
        }}
    """

@dataclass
class ShaderFilterParams:
    white_level: float
    black_level: float
    g_r_coeff: float
    g_b_coeff: float
    # maximal value based on image precision
    max_value: float
    # maximal value based on image type (uint8, etc...)
    max_type: float
    gamma: float
    sharpness: float
    texel_width: float
    texel_height: float
    ref_texel_width: float
    ref_texel_height: float
    
    @staticmethod
    def DeclareInShader() -> str:
        res = ''
        for f in fields(ShaderFilterParams):
            res += f"uniform {f.type.__name__} {f.name};\n"
        return res


class ShaderSources:

    # glsl version
    glslVersion = f"""
        #version {GLSL_VERSION}
    """

    # vertex shader program
    vertexShader = f"""
        {glslVersion}

        {VERT_IN} vec3 vert;
        {VERT_IN} vec2 uV;
        uniform mat4 mvMatrix;
        uniform mat4 pMatrix;
        {OUT} vec2 UV;

        void main() {{
          gl_Position = pMatrix * mvMatrix * vec4(vert, 1.0);
          UV = uV;
        }}
        """

    fragmentShader_apply_filters = """
          vec3 apply_filters(const vec3 input_rgb,
              float max_value, float texture_scale, float max_type, float black_level,
              float g_r_coeff, float g_b_coeff,
              float white_level, float gamma)
          {
            vec3 res = input_rgb;

            /// Black level
            res = res/(max_value*texture_scale)*max_type;
            res = max((res-vec3(black_level).rgb),0);

            /// White balance
            res.r = res.r*g_r_coeff;
            res.b = res.b*g_b_coeff;

            /// Rescale to white level as saturation level
            res = res/(white_level-black_level);
            
            /// Apply gamma
            if (gamma!=1.f)
               res = pow(res, vec3(1.0/gamma).rgb);
            
            return res;
          }
        """

    fragmentShader_declare_filter_params = f"""
     {ShaderFilterParams.DeclareInShader()}
    """

    fragmentShader_sharpen = f"""
        vec4 sharpen_sample(sampler2D image, vec2 coord, vec2 step_size)
        {{
            vec4 center = {TEXTURE}(image, coord);
            if (sharpness == 0.0)
                return center;
            vec2 lo = step_size * 0.5;
            vec2 hi = vec2(1.0) - lo;
            vec4 neighbors = {TEXTURE}(image, clamp(coord + vec2(step_size.x, 0.0), lo, hi))
                           + {TEXTURE}(image, clamp(coord - vec2(step_size.x, 0.0), lo, hi))
                           + {TEXTURE}(image, clamp(coord + vec2(0.0, step_size.y), lo, hi))
                           + {TEXTURE}(image, clamp(coord - vec2(0.0, step_size.y), lo, hi));
            return center + sharpness * (center - neighbors * 0.25);
        }}
    """

    fragmentShader_sharpen_rect = """
        float sharpen_luma_rect(sampler2DRect image, vec2 coord, vec2 resolution)
        {
            float center = texture2DRect(image, coord).r;
            if (sharpness == 0.0)
                return center;
            vec2 lo = vec2(0.5);
            vec2 hi = resolution - lo;
            float neighbors = texture2DRect(image, clamp(coord + vec2(1.0, 0.0), lo, hi)).r
                            + texture2DRect(image, clamp(coord - vec2(1.0, 0.0), lo, hi)).r
                            + texture2DRect(image, clamp(coord + vec2(0.0, 1.0), lo, hi)).r
                            + texture2DRect(image, clamp(coord - vec2(0.0, 1.0), lo, hi)).r;
            return center + sharpness * (center - neighbors * 0.25);
        }
    """

    fragmentShader_yuv2rgb = """
          vec3 yuv2rgb(const vec3 yuv)
          {
            float y = 1.1643*(yuv[0]-0.0625);
            float u = yuv[1]-0.5;
            float v = yuv[2]-0.5;

            float r = y+1.5958*v;
            float g = y-0.39173*u-0.81290*v;
            float b = y+2.017*u;
            return vec3(r,g,b);
          }
        """

        #   Another version
        #   r = y+1.13983*v;
        #   g = y-0.39465*u-0.5806*v;
        #   b = y+2.03211*u;

        #   r = y+1.28033*v;
        #   g = y-0.21482*u-0.38059*v;
        #   b = y+2.12798*u;


    # fragment shader program
    fragmentShader_RGB = f"""
        {glslVersion}
    
        {IN} vec2 UV;
        uniform sampler2D backgroundTexture;
        uniform int channels; // channel representation
        {fragmentShader_declare_filter_params}
        {DECLARE_GLOBAL_COLOUR}
    
        {fragmentShader_apply_filters}
        {fragmentShader_yuv2rgb}
        {fragmentShader_sharpen}

        void main() {{
          {DECLARE_LOCAL_COLOUR}
          colour = sharpen_sample(backgroundTexture, UV, vec2(texel_width, texel_height)).rgb;
          colour = apply_filters(colour,max_value
              , 1 // texture_scale
              , max_type, black_level, g_r_coeff, g_b_coeff, white_level, gamma);
          {RETURN_COLOUR}
        }}
    """


    # fragment shader program
    fragmentShader_YUV420 = f"""
        {glslVersion}
    
        {IN} vec2 UV;
        uniform sampler2D YTex;
        uniform sampler2D UTex;
        uniform sampler2D VTex;
        uniform float texture_scale;
        uniform int channels; // channel representation
        {fragmentShader_declare_filter_params}
        float y,u,v, r, g, b;
        {DECLARE_GLOBAL_COLOUR}
        
        {fragmentShader_apply_filters}
        {fragmentShader_yuv2rgb}
        {fragmentShader_sharpen}

        void main() {{
          {DECLARE_LOCAL_COLOUR}
          y = sharpen_sample(YTex, UV, vec2(texel_width, texel_height)).r*texture_scale;
          u = {TEXTURE}(UTex, UV).r*texture_scale;
          v = {TEXTURE}(VTex, UV).r*texture_scale;

          vec3 rgb = yuv2rgb(vec3(y,u,v));
          colour = apply_filters(rgb,max_value, texture_scale, max_type, black_level, g_r_coeff, g_b_coeff, white_level, gamma);
          {RETURN_COLOUR}
        }}
    """

    fragmentShader_YUV420_twotex = f"""
        {glslVersion}
    
        {IN} vec2 UV;
        uniform sampler2D YTex;
        uniform sampler2D UTex;
        uniform sampler2D VTex;
        uniform sampler2D YTex2;
        uniform sampler2D UTex2;
        uniform sampler2D VTex2;
        uniform float difference_scaling;
        uniform int   overlap_mode;
        uniform float cursor_x;
        uniform float cursor_y;
        uniform float texture_scale;
        uniform int channels; // channel representation
        {fragmentShader_declare_filter_params}
        float y,u,v, r, g, b;
        {DECLARE_GLOBAL_COLOUR}
    
        {fragmentShader_apply_filters}
        {fragmentShader_yuv2rgb}
        {fragmentShader_sharpen}

        void main() {{
          {DECLARE_LOCAL_COLOUR}
          if (overlap_mode==3) {{
            // duplicate rectangle
            float overlap=64;
            float overlap_half = overlap/2;
            float size=1920;
            float width = size*3+2*overlap;
            if ((UV.x<overlap/width)&&(UV.x>=(3*size-overlap)/width)) {{
                y = u = v = 0;
            }} else {{
                if ((UV.x<(0.5*size+overlap)/width)&&(UV.x>=(overlap)/width)) {{
                    vec2 UV2 = UV-vec2(overlap/width,0);
                    y = sharpen_sample(YTex, UV2, vec2(texel_width, texel_height)).r*texture_scale;
                    u = {TEXTURE}(UTex, UV2).r*texture_scale;
                    v = {TEXTURE}(VTex, UV2).r*texture_scale;
                }} else {{
                    if ((UV.x>=(2.5*size+overlap)/width)&&(UV.x<(3*size-overlap)/width)) {{
                        vec2 UV2 = UV+vec2(overlap/width,0);
                        y = sharpen_sample(YTex, UV2, vec2(texel_width, texel_height)).r*texture_scale;
                        u = {TEXTURE}(UTex, UV2).r*texture_scale;
                        v = {TEXTURE}(VTex, UV2).r*texture_scale;
                    }} else {{
                        y = sharpen_sample(YTex, UV, vec2(texel_width, texel_height)).r*texture_scale;
                        u = {TEXTURE}(UTex, UV).r*texture_scale;
                        v = {TEXTURE}(VTex, UV).r*texture_scale;
                    }}
                }}
            }}
            vec3 rgb = yuv2rgb(vec3(y,u,v));
            colour = apply_filters(rgb,max_value, texture_scale, max_type, black_level, g_r_coeff, g_b_coeff, white_level, gamma);
          }} else 
          if (overlap_mode==2) {{
            // duplicate rectangle
            float w = 0.05;
            float h = 0.2;
            float px = cursor_x;
            float py = cursor_y;
            float dx = w*(1.01);
            float dy = 0.0;
            if ((UV.x>px+dx)&&(UV.x<px+dx+w)&&(UV.y>py+dy)&&(UV.y<py+dy+h)) {{
                vec2 UV2 = UV-vec2(dx,dy);
                y = sharpen_sample(YTex2, UV2, vec2(ref_texel_width, ref_texel_height)).r*texture_scale;
                u = {TEXTURE}(UTex2, UV2).r*texture_scale;
                v = {TEXTURE}(VTex2, UV2).r*texture_scale;
            }} else {{
                y = sharpen_sample(YTex, UV, vec2(texel_width, texel_height)).r*texture_scale;
                u = {TEXTURE}(UTex, UV).r*texture_scale;
                v = {TEXTURE}(VTex, UV).r*texture_scale;
            }}
            vec3 rgb = yuv2rgb(vec3(y,u,v));
            colour = apply_filters(rgb,max_value, texture_scale, max_type, black_level, g_r_coeff, g_b_coeff, white_level, gamma);
          }} else {{
            float overlap_pos   = (overlap_mode==0)?UV.x:UV.y;
            float overlap_ratio = (overlap_mode==0)?cursor_x:cursor_y;
            if (difference_scaling>0) {{
                float y2 = {TEXTURE}(YTex2, UV).r*texture_scale;
                float u2 = {TEXTURE}(UTex2, UV).r*texture_scale;
                float v2 = {TEXTURE}(VTex2, UV).r*texture_scale;
                if (overlap_pos<=overlap_ratio) {{
                    y = {TEXTURE}(YTex, UV).r*texture_scale;
                    u = {TEXTURE}(UTex, UV).r*texture_scale;
                    v = {TEXTURE}(VTex, UV).r*texture_scale;
                    vec3 rgb1 = yuv2rgb(vec3(y,u,v));
                    vec3 rgb2 = yuv2rgb(vec3(y2,u2,v2));
                    vec3 rgb_diff = min(max((rgb2-rgb1)*difference_scaling+0.5,0),1);
                    colour = apply_filters(rgb_diff,max_value, texture_scale, max_type, black_level, g_r_coeff, g_b_coeff, white_level, gamma);
                }} else {{
                    float display_y = sharpen_sample(YTex2, UV, vec2(ref_texel_width, ref_texel_height)).r*texture_scale;
                    vec3 rgb = yuv2rgb(vec3(display_y,u2,v2));
                    colour = apply_filters(rgb,max_value, texture_scale, max_type, black_level, g_r_coeff, g_b_coeff, white_level, gamma);
                }}
            }} else {{
                if (overlap_pos<=overlap_ratio) {{
                    y = sharpen_sample(YTex, UV, vec2(texel_width, texel_height)).r*texture_scale;
                    u = {TEXTURE}(UTex, UV).r*texture_scale;
                    v = {TEXTURE}(VTex, UV).r*texture_scale;
                }} else {{
                    y = sharpen_sample(YTex2, UV, vec2(ref_texel_width, ref_texel_height)).r*texture_scale;
                    u = {TEXTURE}(UTex2, UV).r*texture_scale;
                    v = {TEXTURE}(VTex2, UV).r*texture_scale;
                }}
                vec3 rgb = yuv2rgb(vec3(y,u,v));
                colour = apply_filters(rgb,max_value, texture_scale, max_type, black_level, g_r_coeff, g_b_coeff, white_level, gamma);
            }}
          }}
          {RETURN_COLOUR}
        }}
    """

    fragmentShader_YUV420_interlaced = f"""
        {glslVersion}
    
        {IN} vec2 UV;
        uniform sampler2D YTex;
        uniform sampler2D UVTex;
        uniform float texture_scale;
        uniform int channels; // channel representation
        {fragmentShader_declare_filter_params}
        float y = 0,u = 0,v = 0, r, g, b;
        {DECLARE_GLOBAL_COLOUR}
    
        {fragmentShader_apply_filters}
        {fragmentShader_yuv2rgb}
        {fragmentShader_sharpen}

        void main() {{
          {DECLARE_LOCAL_COLOUR}
          y  = sharpen_sample(YTex, UV, vec2(texel_width, texel_height)).r*texture_scale;
          u  = {TEXTURE}(UVTex, UV).r*texture_scale;
          v  = {TEXTURE}(UVTex, UV).g*texture_scale;

          vec3 rgb = yuv2rgb(vec3(y,u,v));
          colour = apply_filters(rgb,max_value, texture_scale, max_type, black_level, g_r_coeff, g_b_coeff, white_level, gamma);
          {RETURN_COLOUR}
        }}
    """

    # Version with 2 textures
    fragmentShader_YUV420_interlaced_twotex = f"""
        {glslVersion}
    
        {IN} vec2 UV;
        uniform sampler2D YTex;
        uniform sampler2D UVTex;
        uniform sampler2D YTex2;
        uniform sampler2D UVTex2;
        uniform float difference_scaling;
        uniform int   overlap_mode;
        uniform float cursor_x;
        uniform float cursor_y;
        uniform float texture_scale;
        uniform int channels; // channel representation
        {fragmentShader_declare_filter_params}
        float y,u,v, r, g, b;
        {DECLARE_GLOBAL_COLOUR}
    
        {fragmentShader_apply_filters}
        {fragmentShader_yuv2rgb}
        {fragmentShader_sharpen}

        void main() {{
          {DECLARE_LOCAL_COLOUR}
          vec3 rgb = yuv2rgb(vec3(y,u,v));
          colour = apply_filters(rgb,max_value, texture_scale, max_type, black_level, g_r_coeff, g_b_coeff, white_level, gamma);
 
          float overlap_pos = (overlap_mode==0)?UV.x:UV.y;
          float overlap_ratio = (overlap_mode==0)?cursor_x:cursor_y;

          if (difference_scaling>0) {{
            float y2 = {TEXTURE}(YTex2,  UV).r*texture_scale;
            float u2 = {TEXTURE}(UVTex2, UV).r*texture_scale;
            float v2 = {TEXTURE}(UVTex2, UV).g*texture_scale;
            if (overlap_pos<=overlap_ratio) {{
                y = {TEXTURE}(YTex,  UV).r*texture_scale;
                u = {TEXTURE}(UVTex, UV).r*texture_scale;
                v = {TEXTURE}(UVTex, UV).g*texture_scale;
                vec3 rgb1 = yuv2rgb(vec3(y,u,v));
                vec3 rgb2 = yuv2rgb(vec3(y2,u2,v2));
                vec3 rgb_diff = min(max((rgb2-rgb1)*difference_scaling+0.5,0),1);
                colour = apply_filters(rgb_diff,max_value, texture_scale, max_type, black_level, g_r_coeff, g_b_coeff, white_level, gamma);
            }} else {{
                float display_y = sharpen_sample(YTex2, UV, vec2(ref_texel_width, ref_texel_height)).r*texture_scale;
                vec3 rgb = yuv2rgb(vec3(display_y,u2,v2));
                colour = apply_filters(rgb,max_value, texture_scale, max_type, black_level, g_r_coeff, g_b_coeff, white_level, gamma);
            }}
          }} else {{
            if (overlap_mode==3) {{
                // EAC2 to EAC transformation
                float overlap=64;
                float overlap_half = overlap/2;
                float size=1920;
                float width = size*3+2*overlap;
                if ((UV.x<overlap/width)&&(UV.x>=(3*size-overlap)/width)) {{
                    y = 0;
                    u = v = texture_scale;
                }} else {{
                    if ((UV.x<(0.5*size+overlap)/width)&&(UV.x>=(overlap)/width)) {{
                        vec2 UV2 = UV-vec2(overlap/width,0);
                        y = sharpen_sample(YTex, UV2, vec2(texel_width, texel_height)).r*texture_scale;
                        u = {TEXTURE}(UVTex, UV2).r*texture_scale;
                        v = {TEXTURE}(UVTex, UV2).g*texture_scale;
                    }} else {{
                        if ((UV.x>=(2.5*size+overlap)/width)&&(UV.x<(3*size-overlap)/width)) {{
                            vec2 UV2 = UV+vec2(overlap/width,0);
                            y = sharpen_sample(YTex, UV2, vec2(texel_width, texel_height)).r*texture_scale;
                            u = {TEXTURE}(UVTex, UV2).r*texture_scale;
                            v = {TEXTURE}(UVTex, UV2).g*texture_scale;
                        }} else {{
                            y = sharpen_sample(YTex, UV, vec2(texel_width, texel_height)).r*texture_scale;
                            u = {TEXTURE}(UVTex, UV).r*texture_scale;
                            v = {TEXTURE}(UVTex, UV).g*texture_scale;
                        }}
                    }}
                }}
            }} else {{
                if (overlap_pos<=overlap_ratio) {{
                    y = sharpen_sample(YTex, UV, vec2(texel_width, texel_height)).r*texture_scale;
                    u = {TEXTURE}(UVTex, UV).r*texture_scale;
                    v = {TEXTURE}(UVTex, UV).g*texture_scale;
                }} else {{
                    y = sharpen_sample(YTex2, UV, vec2(ref_texel_width, ref_texel_height)).r*texture_scale;
                    u = {TEXTURE}(UVTex2, UV).r*texture_scale;
                    v = {TEXTURE}(UVTex2, UV).g*texture_scale;
                }}
            }}
            vec3 rgb = yuv2rgb(vec3(y,u,v));
            colour = apply_filters(rgb,max_value, texture_scale, max_type, black_level, g_r_coeff, g_b_coeff, white_level, gamma);
          }}
          {RETURN_COLOUR}
        }}
    """

    fragmentShader_RAW = f"""
        {glslVersion}
        
        {IN} vec2 UV;
        uniform sampler2D backgroundTexture;
        uniform int channels; // channel representation
        {fragmentShader_declare_filter_params}
        {DECLARE_GLOBAL_COLOUR}

        {fragmentShader_apply_filters}
        {fragmentShader_sharpen}

        {DECLARE_MODULO}

        void main() {{
          {DECLARE_LOCAL_COLOUR}
          vec4 bayer = sharpen_sample(backgroundTexture, UV, vec2(texel_width, texel_height));
          // transform bayer data to RGB
          int r,gr,gb,b;
          r  = mymod(channels,     4);
          gr = mymod(8-channels+1, 4);
          gb = mymod(channels+2,   4);
          b  = mymod(8-channels+3, 4);
          // if (channels==4)      {{ r = 0; gr = 1; gb = 2; b = 3; }} // CH_RGGB = 4 phase 0, bayer 2
          // else if (channels==5) {{ r = 1; gr = 0; gb = 3; b = 2; }} // CH_GRBG = 5 phase 1, bayer 3 
          // else if (channels==6) {{ r = 2; gr = 3; gb = 0; b = 1; }} // CH_GBRG = 6 phase 2, bayer 0
          // else if (channels==7) {{ r = 3; gr = 2; gb = 1; b = 0; }} // CH_BGGR = 7 phase 3, bayer 1 
          // else                  {{r = 0;  gr = 1; gb = 2; b = 3;  }} // this should not happen

          // first retreive black point to get the coefficients right ...
          // 5% of dynamics?
          
          // bayer 2 rgb
          colour.r   = bayer[r];
          colour.g = (bayer[gr]+bayer[gb])/2.0;
          colour.b = bayer[b];

          colour = apply_filters(colour,max_value, 
              1, // texture_scale set to 1 
              max_type, black_level, g_r_coeff, g_b_coeff, white_level, gamma);
          {RETURN_COLOUR}
        }}
    """

    # macOS-only: NV12 IOSurface zero-copy shader (GL_TEXTURE_RECTANGLE, pixel coords)
    # Uses GL_ARB_texture_rectangle; only compiled on macOS
    fragmentShader_NV12_iosurface = f"""
        #version 120
        #extension GL_ARB_texture_rectangle : enable

        {IN} vec2 UV;
        uniform sampler2DRect YTex;
        uniform sampler2DRect CbCrTex;
        uniform vec2 u_resolution;   // luma pixel dimensions (width, height)
        uniform float texture_scale;
        uniform int channels;
        {fragmentShader_declare_filter_params}
        {DECLARE_GLOBAL_COLOUR}

        {fragmentShader_apply_filters}
        {fragmentShader_yuv2rgb}
        {fragmentShader_sharpen_rect}

        void main() {{
          {DECLARE_LOCAL_COLOUR}
          vec2 coord = UV * u_resolution;
          float y = sharpen_luma_rect(YTex, coord, u_resolution) * texture_scale;
          vec2  cbcr = texture2DRect(CbCrTex, coord * 0.5).rg * texture_scale;  // Cb=.r, Cr=.g
          vec3 rgb = yuv2rgb(vec3(y, cbcr.r, cbcr.g));
          colour = apply_filters(rgb, max_value, texture_scale, max_type,
                                 black_level, g_r_coeff, g_b_coeff, white_level, gamma);
          {RETURN_COLOUR}
        }}
    """

    fragmentShader_NV12_iosurface_twotex = f"""
        #version 120
        #extension GL_ARB_texture_rectangle : enable

        {IN} vec2 UV;
        uniform sampler2DRect YTex;
        uniform sampler2DRect CbCrTex;
        uniform sampler2DRect YTex2;
        uniform sampler2DRect CbCrTex2;
        uniform float difference_scaling;
        uniform int   overlap_mode;
        uniform float cursor_x;
        uniform float cursor_y;
        uniform vec2 u_resolution;   // luma pixel dimensions (width, height)
        uniform vec2 u_resolution2;  // reference luma pixel dimensions (width, height)
        uniform float texture_scale;
        uniform int channels;
        {fragmentShader_declare_filter_params}
        {DECLARE_GLOBAL_COLOUR}

        {fragmentShader_apply_filters}
        {fragmentShader_yuv2rgb}
        {fragmentShader_sharpen_rect}

        void main() {{
          {DECLARE_LOCAL_COLOUR}
          vec2 coord = UV * u_resolution;
          float y = texture2DRect(YTex,   coord).r * texture_scale;
          vec2  cbcr = texture2DRect(CbCrTex, coord * 0.5).rg * texture_scale;  // Cb=.r, Cr=.g
          vec3 rgb = yuv2rgb(vec3(y, cbcr.r, cbcr.g));
          colour = apply_filters(rgb, max_value, texture_scale, max_type,
                                 black_level, g_r_coeff, g_b_coeff, white_level, gamma);

          
          float overlap_pos = (overlap_mode==0)?UV.x:UV.y;
          float overlap_ratio = (overlap_mode==0)?cursor_x:cursor_y;
          vec2 coord2 = UV * u_resolution2;
          if (difference_scaling>0) {{
              float y2 = texture2DRect(YTex2,   coord2).r * texture_scale;
              vec2 cbcr2 = texture2DRect(CbCrTex2, coord2 * 0.5).rg * texture_scale;
              if (overlap_pos<=overlap_ratio) {{
                  vec3 rgb1 = rgb;
                  vec3 rgb2 = yuv2rgb(vec3(y2,cbcr2.r, cbcr2.g));
                  vec3 rgb_diff = min(max((rgb2-rgb1)*difference_scaling+0.5,0),1);
                  colour = apply_filters(rgb_diff,max_value, texture_scale, max_type, black_level, g_r_coeff, g_b_coeff, white_level, gamma);
              }} else {{
                  float display_y = sharpen_luma_rect(YTex2, coord2, u_resolution2) * texture_scale;
                  vec3 rgb = yuv2rgb(vec3(display_y,cbcr2.r, cbcr2.g));
                  colour = apply_filters(rgb,max_value, texture_scale, max_type, black_level, g_r_coeff, g_b_coeff, white_level, gamma);
              }}
          }} else {{
            // skip overlap_mode==3 for now, as it is not supported for NV12 IOSurface
            if (overlap_pos<=overlap_ratio) {{
                y = sharpen_luma_rect(YTex, coord, u_resolution) * texture_scale;
                cbcr = texture2DRect(CbCrTex, coord * 0.5).rg * texture_scale;
            }} else {{
                y = sharpen_luma_rect(YTex2, coord2, u_resolution2) * texture_scale;
                cbcr = texture2DRect(CbCrTex2, coord2 * 0.5).rg * texture_scale;
            }}
            vec3 rgb = yuv2rgb(vec3(y, cbcr.r, cbcr.g));
            colour = apply_filters(rgb, max_value, texture_scale, max_type,
                                    black_level, g_r_coeff, g_b_coeff, white_level, gamma);
          }}

          {RETURN_COLOUR}
        }}
    """

