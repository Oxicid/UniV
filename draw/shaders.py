# SPDX-FileCopyrightText: 2026 Oxicid
# SPDX-License-Identifier: GPL-3.0-or-later

import bpy
import gpu
import textwrap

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
STRETCH_ANGLE_UV = None
FLIPPED_FACE_UV = None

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

constants = """
#define M_PI 3.14159265358979323846f

"""

linalg = constants + """

float2 angle_to_v2(float angle)
{
    return float2(cos(angle), sin(angle));
}

float angle_normalized_v2v2(float2 v1, float2 v2)
{
    v1 = normalize(v1);
    v2 = normalize(v2);
    return acos(dot(v1, v2));
    /* this is the same as acos(dot_v3v3(v1, v2)), but more accurate */
    bool q = (dot(v1, v2) >= 0.0f);
    float2 v = (q) ? (v1 - v2) : (v1 + v2);
    float a = 2.0f * asin(length(v) / 2.0f);
    return M_PI;
    return (q) ? a : M_PI - a;
}

float inv_lerp(float a, float b, float v){
    float ratio_range = b - a;
    return (ratio_range != 0.0f) ? ((v - a) / ratio_range): 0.0f;
    }

float remap(float v, float i_min, float i_max, float o_min, float o_max) {
    return mix(o_min, o_max, inv_lerp(i_min, i_max, v));
}


vec4 mix3(vec4 a, vec4 b,vec4 c, float ratio)
{
    /* Interpolate three colors. */
    if (ratio < 0.5f) {
      return mix(a, b, ratio * 2.0f);
    }
    else {
     return mix(b, c, (ratio - 0.5f) * 2.0f);
    }
}

"""
def dots_pattern(scale=0.15, radius=0.25):
    defines = f"#define dots_scale {scale} \n#define dots_radius {radius}\n"
    return defines + textwrap.dedent("""
        float dots_pattern(vec2 uv, float opacity)
        {
            uv *= dots_scale; 
            uv.x = uv.x - (uv.y * 0.333);
            uv = fract(uv) * 2.0 - 1.0;
            uv.x = uv.x + (uv.y * 0.333);

            float grad = fract(length(uv) * dots_radius);
            float alpha = min(grad, dots_radius/1.5);
            return mix(0.0, alpha, opacity);
        }
""")

def add_color_defs_vec4(rgba, color_var_name="color"):
    r, g, b, a = rgba
    return f"\nconst vec4 {color_var_name} = vec4({r:.6f}, {g:.6f}, {b:.6f}, {a:.6f});\n"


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
        cls.init_stretch_angle()
        cls.init_flipped_face()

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

        vertex_source = textwrap.dedent("""
        void main()
        {
            vec4 clip_ = mvp * vec4(pos, 1.0);
            clip_.z -= 0.00005 * clip_.w;
            gl_Position = clip_;

            fpos = pos;
        }
        """)

        defs = dots_pattern() + add_color_defs_vec4(preferences.prefs().overlay_3d_uv_face_color)
        fragment_source = defs + textwrap.dedent("""
        void main()
        {
            vec3 n = normalize(cross(dFdx(fpos), dFdy(fpos)));
            n = normalize(normal_matrix * n);

            float derive_z = sqrt(1.0f - light_dir.x*light_dir.x - light_dir.y*light_dir.y);
            vec3 light_dir_ = vec3(light_dir, derive_z);

            float lambert_light = max(dot(n, light_dir_), 0.3);
            vec3 shaded = color.rgb * lambert_light;

            float alpha = (0.5f - (dots_pattern(gl_FragCoord.xy, 2.0f))) * color.a;
            
            if (gl_FrontFacing) {
                 fragColor = vec4(shaded, alpha);
            } else {
                 fragColor = vec4(shaded * 0.6, alpha + 0.1f);
            }
        }
        """)

        shader_info.vertex_source(vertex_source)
        shader_info.fragment_source(fragment_source)


        global FLAT_SHADING_UNIFORM_COLOR_3D_FOR_UV_FACE_SELECT
        FLAT_SHADING_UNIFORM_COLOR_3D_FOR_UV_FACE_SELECT = gpu.shader.create_from_info(shader_info)

    @classmethod
    def init_flipped_face(cls):
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "viewProjectionMatrix")

        info.vertex_in(0, "VEC2", "pos")

        info.fragment_out(0, "VEC4", "fragColor")

        from ..preferences import prefs
        pref = prefs()

        vertex_source = textwrap.dedent("""
        void main() {
            gl_Position = viewProjectionMatrix * vec4(pos, .0, 1.0);
        }
        """)

        mult = 1.25
        fragment_source_pre = dots_pattern(scale=0.1 * mult, radius=0.5 * mult)
        fragment_source_pre += add_color_defs_vec4(pref.overlay_2d_uv_flipped_face_color, color_var_name="flipped_face_color")
        fragment_source = fragment_source_pre + textwrap.dedent(
        """
        void main() {   
            float opacity = (1.0-dots_pattern(gl_FragCoord.xy, 1)) * flipped_face_color.a;
            fragColor = flipped_face_color * ((opacity * opacity) * 2.2);
        }
        """)

        info.vertex_source(vertex_source)
        info.fragment_source(fragment_source)

        global FLIPPED_FACE_UV
        FLIPPED_FACE_UV = gpu.shader.create_from_info(info)

    @classmethod
    def init_stretch_area(cls):
        vert_out = gpu.types.GPUStageInterfaceInfo("UniV")
        vert_out.flat("VEC4", "stretch_color")

        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "viewProjectionMatrix")
        info.push_constant("FLOAT", "total_area_ratio")

        info.vertex_in(0, "VEC2", "pos")
        info.vertex_in(1, "FLOAT", "area_aspect_ratio")
        info.vertex_out(vert_out)

        info.fragment_out(0, "VEC4", "fragColor")

        from ..preferences import prefs
        pref = prefs()

        stretch_colors = (f"vec4 stretch_small = vec4{tuple(pref.overlay_2d_uv_stretch_color_small)};"
                          f"vec4 stretch_neutral = vec4{tuple(pref.overlay_2d_uv_stretch_color_neutral)};"
                          f"vec4 stretch_large = vec4{tuple(pref.overlay_2d_uv_stretch_color_large)};")


        info.vertex_source(linalg + stretch_colors + """
        void main() 
        {
            gl_Position = viewProjectionMatrix * vec4(pos, .0, 1.0);

            float max_tot_area_ratio = total_area_ratio * 2.0f;
            float min_tot_area_ratio = total_area_ratio - (max_tot_area_ratio - total_area_ratio);

            float stretch = remap(area_aspect_ratio, min_tot_area_ratio, max_tot_area_ratio, 0.00, 1.0);
            stretch_color = mix3(stretch_small, stretch_neutral, stretch_large, clamp(stretch, 0.0f, 1.0f));
        }
        """)

        if pref.overlay_2d_show_uv_flipped_face:
            defs = add_color_defs_vec4(pref.overlay_2d_uv_flipped_face_color, color_var_name="flipped_face_color")

            mult = 1.25
            info.fragment_source(defs + dots_pattern(scale=0.1 * mult, radius=0.5 * mult) + """
            void main() 
            {   
                if (gl_FrontFacing) {
                     fragColor = stretch_color;
                } else {
                     float opacity = (1.0-dots_pattern(gl_FragCoord.xy, 1)) * flipped_face_color.a;
                     fragColor = mix(stretch_color, flipped_face_color, (opacity * opacity) * 2.2);
                }    
            }
            """)
        else:
            info.fragment_source("""
            void main() 
            {   
                fragColor = stretch_color;
            }
            """)

        global STRETCH_AREA_UV
        STRETCH_AREA_UV = gpu.shader.create_from_info(info)

    @classmethod
    def init_stretch_angle(cls):
        vert_out = gpu.types.GPUStageInterfaceInfo("UniV")
        vert_out.smooth("VEC4", "stretch_color")

        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "viewProjectionMatrix")
        info.push_constant("FLOAT", "aspect")

        info.vertex_in(0, "VEC2", "pos")
        info.vertex_in(1, "FLOAT", "angles_3d")
        info.vertex_in(2, "VEC2", "angles_uv")
        info.vertex_out(vert_out)

        info.fragment_out(0, "VEC4", "fragColor")

        from ..preferences import prefs
        pref = prefs()

        stretch_colors = (f"vec4 stretch_small = vec4{tuple(pref.overlay_2d_uv_stretch_color_small)};"
                          f"vec4 stretch_neutral = vec4{tuple(pref.overlay_2d_uv_stretch_color_neutral)};"
                          f"vec4 stretch_large = vec4{tuple(pref.overlay_2d_uv_stretch_color_large)};")


        info.vertex_source(linalg + stretch_colors + """
        void main() 
        {
            gl_Position = viewProjectionMatrix * vec4(pos, 0.0f, 1.0f);

            float2 v1 = angle_to_v2(angles_uv.x) * float2(aspect, 1.0f);
            float2 v2 = angle_to_v2(angles_uv.y) * float2(aspect, 1.0f);
            float restored_angle_uv = angle_normalized_v2v2(v1 , v2 ) / M_PI;

            float stretch = restored_angle_uv - (angles_3d * (1.0f / M_PI));
            stretch = (stretch * -2.0f) + 0.5f;
            stretch_color = mix3(stretch_small, stretch_neutral, stretch_large, stretch);
        }
        """)

        if pref.overlay_2d_show_uv_flipped_face:
            defs = add_color_defs_vec4(pref.overlay_2d_uv_flipped_face_color, color_var_name="flipped_face_color")

            mult = 1.25
            info.fragment_source(defs + dots_pattern(scale=0.1 * mult, radius=0.5 * mult) + """
            void main() 
            {   
                if (gl_FrontFacing) {
                     fragColor = stretch_color;
                } else {
                     float opacity = (1.0-dots_pattern(gl_FragCoord.xy, 1)) * flipped_face_color.a;
                     fragColor = mix(stretch_color, flipped_face_color, (opacity * opacity) * 2.2);
                }    
            }
            """)
        else:
            info.fragment_source("""
            void main() 
            {   
                fragColor = stretch_color;
            }
            """)

        global STRETCH_ANGLE_UV
        STRETCH_ANGLE_UV = gpu.shader.create_from_info(info)
