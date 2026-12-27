# SPDX-FileCopyrightText: 2026 Oxicid
# SPDX-License-Identifier: GPL-3.0-or-later

import bpy
import gpu

VK_ENABLED = False

# Deprecated: ('2D_FLAT_COLOR', '2D_IMAGE', '2D_SMOOTH_COLOR', '2D_UNIFORM_COLOR', '3D_FLAT_COLOR',
# '3D_IMAGE', '3D_SMOOTH_COLOR', '3D_UNIFORM_COLOR', '3D_POLYLINE_FLAT_COLOR', '3D_POLYLINE_SMOOTH_COLOR', '3D_POLYLINE_UNIFORM_COLOR')

UNIFORM_COLOR_2D = None
UNIFORM_COLOR_3D = None

SMOOTH_COLOR_2D = None
SMOOTH_COLOR_3D = None

POLYLINE_FLAT_COLOR_2D = None
POLYLINE_FLAT_COLOR_3D = None


# The color doesn't go into the shader, so it's hardcoded as a constant that gets updated when the color changes.
FLAT_SHADING_UNIFORM_COLOR_3D_FOR_UV_FACE_SELECT = None

STRETCH_AREA_UV = None

POLYLINE_UNIFORM_COLOR_2D = None  # Edge Shader with width support
POLYLINE_UNIFORM_COLOR_3D = None  # DEPRECATE (used for 3.4 and less version)

POINT_UNIFORM_COLOR_2D = None  # Edge Shader with width support
POINT_UNIFORM_COLOR_3D = None  # DEPRECATE for 3.4 and less version

IMG_SHADER_3D = None

set_line_width = lambda width: None
set_line_width_vk = lambda shader, width=2.0: None
set_point_size = gpu.state.point_size_set

blend_set_alpha = lambda: gpu.state.blend_set("ALPHA")
blend_set_alpha_premult = lambda: gpu.state.blend_set("ALPHA_PREMULT")
blend_set_none = lambda: gpu.state.blend_set("NONE")

depth_test_set_less = lambda: gpu.state.depth_test_set("LESS")
depth_test_set_none = lambda: gpu.state.depth_test_set("NONE")


class Shaders:

    @classmethod
    def init_shaders(cls):
        cls.init_functions()

        # ----------

        global SMOOTH_COLOR_2D
        global SMOOTH_COLOR_3D

        if bpy.app.version >= (3, 5, 0):
            SMOOTH_COLOR_2D = SMOOTH_COLOR_3D = gpu.shader.from_builtin("SMOOTH_COLOR")
        else:
            SMOOTH_COLOR_2D = gpu.shader.from_builtin("2D_SMOOTH_COLOR")
            SMOOTH_COLOR_3D = gpu.shader.from_builtin("3D_SMOOTH_COLOR")

        # ----------

        global POLYLINE_FLAT_COLOR_2D
        global POLYLINE_FLAT_COLOR_3D

        if bpy.app.version >= (3, 5, 0):
            POLYLINE_FLAT_COLOR_2D = POLYLINE_FLAT_COLOR_3D = gpu.shader.from_builtin(
                "POLYLINE_FLAT_COLOR"
            )
        else:
            POLYLINE_FLAT_COLOR_2D = gpu.shader.from_builtin("2D_FLAT_COLOR")
            POLYLINE_FLAT_COLOR_3D = gpu.shader.from_builtin("3D_POLYLINE_FLAT_COLOR")

        # ---------- gpu.shader.from_builtin('POLYLINE_FLAT_COLOR')

        global POLYLINE_UNIFORM_COLOR_2D
        if VK_ENABLED:
            POLYLINE_UNIFORM_COLOR_2D = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        else:
            if bpy.app.version >= (3, 5, 0):
                POLYLINE_UNIFORM_COLOR_2D = gpu.shader.from_builtin("UNIFORM_COLOR")
            else:
                POLYLINE_UNIFORM_COLOR_2D = gpu.shader.from_builtin("2D_UNIFORM_COLOR")

        global POLYLINE_UNIFORM_COLOR_3D
        if bpy.app.version >= (3, 5, 0):
            POLYLINE_UNIFORM_COLOR_3D = POLYLINE_UNIFORM_COLOR_2D
        else:
            POLYLINE_UNIFORM_COLOR_3D = gpu.shader.from_builtin("3D_UNIFORM_COLOR")

        # ----------

        global POINT_UNIFORM_COLOR_2D
        if VK_ENABLED:
            POINT_UNIFORM_COLOR_2D = gpu.shader.from_builtin("POINT_UNIFORM_COLOR")
        else:
            POINT_UNIFORM_COLOR_2D = gpu.shader.from_builtin(
                "2D_UNIFORM_COLOR" if bpy.app.version < (3, 5, 0) else "UNIFORM_COLOR"
            )

        global POINT_UNIFORM_COLOR_3D
        if bpy.app.version >= (3, 5, 0):
            POINT_UNIFORM_COLOR_3D = POINT_UNIFORM_COLOR_2D
        else:
            POINT_UNIFORM_COLOR_3D = gpu.shader.from_builtin("3D_UNIFORM_COLOR")

        # ----------

        global UNIFORM_COLOR_2D
        if bpy.app.version >= (3, 5, 0):
            UNIFORM_COLOR_2D = gpu.shader.from_builtin("UNIFORM_COLOR")
        else:
            UNIFORM_COLOR_2D = gpu.shader.from_builtin("2D_UNIFORM_COLOR")

        global UNIFORM_COLOR_3D
        if bpy.app.version >= (3, 5, 0):
            UNIFORM_COLOR_3D = UNIFORM_COLOR_2D
        else:
            POINT_UNIFORM_COLOR_3D = gpu.shader.from_builtin("3D_UNIFORM_COLOR")

        global IMG_SHADER_3D
        IMG_SHADER_3D = cls.create_img_shader()

    @classmethod
    def init_functions(cls):
        global VK_ENABLED
        draw_engine_type = getattr(gpu.platform, "backend_type_get", None)
        if draw_engine_type:
            VK_ENABLED = draw_engine_type() == "VULKAN"

        if VK_ENABLED:
            global set_line_width_vk

            def _set_line_width_vk(shader, width=2.0):
                shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
                shader.uniform_float("lineWidth", width)

            set_line_width_vk = _set_line_width_vk
        else:
            global set_line_width
            global set_point_size

            global blend_set_alpha
            global blend_set_alpha_premult
            global blend_set_none

            global depth_test_set_less
            global depth_test_set_none

            if bpy.app.version >= (3, 5, 0):
                set_line_width = gpu.state.line_width_set
            else:
                import bgl

                set_line_width = bgl.glLineWidth
                set_point_size = bgl.glPointSize

                blend_set_alpha = lambda: bgl.glEnable(bgl.GL_BLEND)
                blend_set_alpha_premult = lambda: bgl.glEnable(bgl.GL_BLEND); bgl.glBlendFunc(bgl.GL_ONE, bgl.GL_ONE_MINUS_SRC_ALPHA)
                blend_set_none = lambda: bgl.glDisable(bgl.GL_BLEND)

                depth_test_set_less = lambda: bgl.glEnable(bgl.GL_DEPTH_TEST)
                bgl.glEnable(bgl.GL_LINE_SMOOTH)
                depth_test_set_none = lambda: bgl.glDisable(bgl.GL_LINE_SMOOTH)
                bgl.glDisable(bgl.GL_DEPTH_TEST)

        cls.init_flat_shading_uniform_color()
        cls.init_stretch_area()

    @staticmethod
    def create_img_shader() -> tuple[gpu.types.GPUBatch, gpu.types.GPUShader]:
        # Drawing the generated texture in 3D space
        #############################################
        vert_out = gpu.types.GPUStageInterfaceInfo("my_interface")
        vert_out.smooth("VEC2", "uvInterp")
        shader_info = gpu.types.GPUShaderCreateInfo()
        shader_info.push_constant("MAT4", "viewProjectionMatrix")
        # shader_info.push_constant('MAT4', "modelMatrix")

        shader_info.sampler(0, "FLOAT_2D", "image")
        shader_info.vertex_in(0, "VEC2", "position")
        shader_info.vertex_in(1, "VEC2", "uv")

        shader_info.vertex_out(vert_out)
        shader_info.fragment_out(0, "VEC4", "FragColor")
        shader_info.vertex_source(
            "void main()"
            "{"
            "  uvInterp = uv;"
            "  gl_Position = viewProjectionMatrix * vec4(position, 0.0, 1.0);"
            "}"
        )
        shader_info.fragment_source("void main()" "{" "  FragColor = texture(image, uvInterp);" "}")
        return gpu.shader.create_from_info(shader_info)

    @staticmethod
    def get_round_shape_vertex():
        vertex_shader = """
            uniform mat4 ModelViewProjectionMatrix;
            in vec3 pos;
    
            void main()
            {
                gl_Position = ModelViewProjectionMatrix * vec4(pos, 0.999);
            }
        """
        # draw a round yellow shape to represent a vertex
        fragment_shader = """
            void main()
            {
                float r = 0.0, delta = 0.0, alpha = 0.0;
                vec2 cxy = 2.0 * gl_PointCoord - 1.0;
                r = dot(cxy, cxy);
    
                if (r > 1.0) {
                    discard;
                }
    
                gl_FragColor = vec4(1.0, 1.0, 0.0, 1);
            }
        """
        return vertex_shader, fragment_shader

    @classmethod
    def init_flat_shading_uniform_color(cls):
        vert_out = gpu.types.GPUStageInterfaceInfo("UniV")
        vert_out.smooth("VEC3", "fpos")

        shader_info = gpu.types.GPUShaderCreateInfo()
        shader_info.push_constant("MAT4", "mvp")
        shader_info.push_constant("MAT3", "normal_matrix")
        shader_info.push_constant("VEC2", "light_dir")

        shader_info.vertex_in(0, "VEC3", "pos")
        shader_info.vertex_out(vert_out)
        shader_info.fragment_out(0, "VEC4", "fragColor")

        from .. import preferences

        r, g, b, a = preferences.univ_settings().overlay_3d_uv_face_color
        color_glsl_constant = f"\nconst vec4 color = vec4({r:.6f}, {g:.6f}, {b:.6f}, {a:.6f});\n\n"

        dither_functions = color_glsl_constant + """
        #define scale 0.15
        #define radius 0.25
        
        float dots_pattern(vec2 uv)
        {
            uv *= scale; 
            uv.x = uv.x - (uv.y * 0.333);
            uv = fract(uv) * 2.0 - 1.0;
            uv.x = uv.x + (uv.y * 0.333);
        
            float grad = fract(length(uv) * radius);
            float alpha = min(grad, radius/1.5);
            return mix(0.0, alpha, color.a);
        }
        """

        shader_info.vertex_source(dither_functions+ """
        void main()
        {
            vec4 clip_ = mvp * vec4(pos, 1.0);
            clip_.z -= 0.00005 * clip_.w;
            gl_Position = clip_;

            fpos = pos;
        }
        """)

        shader_info.fragment_source(dither_functions + """
        void main()
        {
            vec3 n = normalize(cross(dFdx(fpos), dFdy(fpos)));
            n = normalize(normal_matrix * n);
            
            float derive_z = sqrt(1.0f - light_dir.x*light_dir.x - light_dir.y*light_dir.y);
            vec3 light_dir_ = vec3(light_dir, derive_z);
            
            float lambert_light = max(dot(n, light_dir_), 0.3);
            vec3 shaded = color.rgb * lambert_light;

            if (gl_FrontFacing) {
                 fragColor = vec4(shaded, dots_pattern(gl_FragCoord.xy));
            } else {
                 fragColor = vec4(shaded * 0.6, dots_pattern(gl_FragCoord.xy));
            }
        }
        """)

        global FLAT_SHADING_UNIFORM_COLOR_3D_FOR_UV_FACE_SELECT
        FLAT_SHADING_UNIFORM_COLOR_3D_FOR_UV_FACE_SELECT = gpu.shader.create_from_info(shader_info)

    @classmethod
    def init_stretch_area(cls):
        vert_out = gpu.types.GPUStageInterfaceInfo("UniV")
        vert_out.flat("FLOAT", "aspect")

        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "viewProjectionMatrix")
        info.push_constant("FLOAT", "total_area_ratio")

        info.vertex_in(0, "VEC2", "pos")
        info.vertex_in(1, "FLOAT", "input_aspect_ratio")
        info.vertex_out(vert_out)

        info.fragment_out(0, "VEC4", "fragColor")

        # from .. import preferences
        extra_fn = """
        float inv_lerp(float a, float b, float v){
            float ratio_range = b - a;
            return (ratio_range != 0.0f) ? ((v - a) / ratio_range): 0.0f;
            }
        
        float remap(float v, float i_min, float i_max, float o_min, float o_max) {
            return mix(o_min, o_max, inv_lerp(i_min, i_max, v));}
        
        vec4 stretch_to_rgba(float ratio)
        {
            float r = 0.0;
            float g = 0.0;
            float b = 0.0;
            
            /* Interpolate three colors. */
            if (ratio < 0.5) {
              r = mix(1.0, 0.0 - 1.0, ratio);
              g = mix(0.0, 1.0 * 2.0, ratio);
            }
            else {
              g = mix(1.0 * 2.0, 0.0, ratio);
              b = mix(0.0 - 1.0, 1.0, ratio);
            }

            float alpha = abs(ratio - 0.50) * 1.5;
            alpha = min(alpha*alpha, 0.15);
            
            return vec4(r, g, b, alpha);
        }
        
        """

        info.vertex_source(extra_fn + """
        void main() 
        {
            gl_Position = viewProjectionMatrix * vec4(pos, .0, 1.0);
            aspect = input_aspect_ratio;
        }
        """)

        info.fragment_source(extra_fn + """
        void main() 
        {   
            float max_tot_area_ratio = total_area_ratio * 2.0f;
            float min_tot_area_ratio = total_area_ratio - (max_tot_area_ratio - total_area_ratio);
            
            float stretch = remap(aspect, min_tot_area_ratio, max_tot_area_ratio, 0.00, 1.0);
            fragColor = stretch_to_rgba(stretch);
        }
        """)

        global STRETCH_AREA_UV
        STRETCH_AREA_UV = gpu.shader.create_from_info(info)

