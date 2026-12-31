# SPDX-FileCopyrightText: 2026 Oxicid
# SPDX-License-Identifier: GPL-3.0-or-later

import bpy  # noqa
import numpy as np
import platform
import typing
import ctypes
from .. import btypes
from .. import utypes
from .. import utils
from ctypes import c_int, c_float, c_double, c_void_p, c_bool, POINTER, byref, py_object

EXPECTED_FASTAPI_VERSION = 10


class FastAPI:
    lib: ctypes.CDLL | None = None
    failed_version = -1

    @classmethod
    def load(cls):
        cls.lib = cls.load_lib("univ_fastapi", expected_version=EXPECTED_FASTAPI_VERSION, load_from_tmp=False)
        if cls.lib.version() != EXPECTED_FASTAPI_VERSION:
            cls.failed_version = cls.lib.version()
            print(f"UniV: FastAPI: Expected version {EXPECTED_FASTAPI_VERSION}, given: {cls.lib.version()!r}.")
            cls.close()
            return

        bversion = c_int.in_dll(cls.lib, 'bversion')
        bversion.value = cls.version_to_int()
        cls.failed_version = -1
        error_msg = ("UniV: The FastAPI load was interrupted due to changes in Python's structure. \n "
                     "Download the latest version to ensure that this issue has been resolved. \n "
                     "Otherwise, submit a bug report specifying your OS and Blender version.")

        try:
            if not cls.init_offsets():
                cls.close()
                print(error_msg)
                return

            cls.init_py_api()
            cls.init_linear_solver()
            cls.init_extract_data()
            cls.init_c_umesh()
            cls.init_c_island()
            cls.init_c_utils()
            cls.init_c_ray()
        except: # noqa
            import traceback
            traceback.print_exc()

            cls.close()
            print(error_msg)
            return

    @classmethod
    def close(cls):
        if cls.lib is None:
            return

        handle = cls.lib._handle
        cls.lib = None  # decref

        success = False
        match platform.system():
            case "Windows":
                dll_close = ctypes.windll.kernel32.FreeLibrary  # noqa
                success = dll_close(ctypes.c_void_p(handle)) != 0

            case "Darwin":
                stdlib = ctypes.CDLL("libc.dylib")
                dll_close = stdlib.dlclose
                success = dll_close(ctypes.c_void_p(handle)) == 0
            case "Linux":
                try:
                    stdlib = ctypes.CDLL("")
                except OSError:
                    stdlib = ctypes.CDLL("libc.so")

                dll_close = stdlib.dlclose
                dll_close.argtypes = [ctypes.c_void_p]

                success = dll_close(ctypes.c_void_p(handle)) == 0
            case platform_:
                raise NotImplementedError(f"Unknown platform: {platform_!r}.")

        if not success:
            print("UniV: FastAPI: Can't unload shared library.")
        import gc

        gc.collect()  # clear for free lib

    @staticmethod
    def load_lib(
            lib_name: str,
            expected_version,
            root_path=None,
            lib_ext: typing.Literal["dll", "so", "dylib"] | None = None,
            load_from_tmp=True
    ):
        import glob
        import time
        import shutil
        import tempfile
        import traceback
        # from ctypes import CDLL
        from ctypes import PyDLL as CDLL  # noqa
        from pathlib import Path

        lib_prefix = ""
        if lib_ext is None:
            import platform

            system = platform.system()
            if system == "Windows":
                lib_ext = "dll"
            elif system == "Darwin":
                lib_ext = "dylib"
            else:
                lib_ext = "so"
                lib_prefix = "lib"

        if root_path is None:
            root_path = Path(__file__).parent.parent.parent
        else:
            root_path = Path(root_path)

        # search 'univ' folder
        univ_dir = None
        for upath in root_path.iterdir():
            if upath.is_dir():
                name = upath.name.lower()
                if name.startswith("univ") and name != "univ_pro":
                    univ_dir = upath
                    break

        assert univ_dir is not None, f"No directory starting with 'univ' found in {root_path!r}"

        # recursive search lib
        start_name = f"{lib_prefix}{lib_name}"
        lib_filename = f"{start_name}.{lib_ext}"

        if load_from_tmp:
            # Get lib from tempfile first.
            tmpdir = Path(tempfile.gettempdir())
            tmp_pattern = str(tmpdir / start_name) + f"_*.{lib_ext}"

            for tmp_candidate in glob.glob(tmp_pattern):
                try:
                    lib = CDLL(str(tmp_candidate))
                    if not hasattr(lib, "version"):
                        continue

                    if lib.version() != expected_version:
                        continue

                    # print(f"UniV: Load Lib: Load from temp dir: {tmp_candidate!r}")
                    return lib
                except:  # noqa
                    pass

        candidates = list(univ_dir.rglob(lib_filename))

        lib = None
        last_err = None

        for i, upath in enumerate(candidates):
            orig_upath = upath
            try:
                if load_from_tmp:
                    # Store library to tempfile, to avoid remove/reinstall lock.
                    current_time = time.strftime("%Y%m%d-%H%M%S")
                    if i:
                        current_time += f"_{i}"  # For avoid additional conflicts.

                    temp_lib_filename = f"{start_name}_{current_time}.{lib_ext}"
                    tmp = tmpdir / temp_lib_filename  # noqa
                    try:
                        shutil.copy2(upath, tmp)
                        upath = tmp  # Replace with temp file, other else load from addon directory.
                    except:  # noqa
                        print(
                            f"UniV: Load Lib: Cant copy {lib_name!r} library to temp folder, "
                            f"for avoid locking when reload/remove addon."
                        )
                        traceback.print_exc()

                # Load Lib.
                lib = CDLL(str(upath))
                if lib.version() != expected_version:
                    print(
                        f"UniV: Load Lib: File {orig_upath!r} has incompatible version {lib.version()!r}, "
                        f"expected {expected_version!r}."
                    )
                    continue

                break
            except OSError as e:
                last_err = e

        if lib is None:
            raise OSError(
                f"Could not load {lib_filename}. Tried: {candidates!r}\nLast error: {last_err}"
            )
        return lib

    @staticmethod
    def version_to_int() -> int:
        v = bpy.app.version
        assert all(n <= 99 for n in bpy.app.version)
        return int(f"{v[0]}{str(v[1]).zfill(2)}{str(v[2]).zfill(2)}")

    @classmethod
    def init_offsets(cls) -> bool:
        Py_BM_elem_offset = ctypes.c_size_t.in_dll(cls.lib, 'Py_BM_elem_offset')
        Py_BM_elem_offset.value = getattr(btypes.BPy_BMElem.ele, "offset")

        PyObject_ob_type_offset = ctypes.c_size_t.in_dll(cls.lib, "PyObject_ob_type_offset")
        PyObject_ob_type_offset.value = btypes.PyObject_HEAD.ob_type.offset

        PyObject_VAR_HEAD_ob_size_offset = ctypes.c_size_t.in_dll(cls.lib, "PyObject_VAR_HEAD_ob_size_offset")
        PyObject_VAR_HEAD_ob_size_offset.value = btypes.PyObject_VAR_HEAD.ob_size.offset


        tmp_lst = [-6, -5, 0, 1, 256, 257]
        c_PyList = btypes.PyObject_VAR_HEAD.from_address(id(tmp_lst))
        PyList_type_address = ctypes.c_void_p.in_dll(cls.lib, "PyList_type_address")
        PyList_type_address.value = c_PyList.ob_base.ob_type

        PyList_ob_item_offset = ctypes.c_size_t.in_dll(cls.lib, "PyList_ob_item_offset")
        PyList_ob_item_offset.value = getattr(btypes.PyList.ob_item, "offset")


        tmp_tuple = tuple(tmp_lst)
        c_PyTuple = btypes.PyObject_VAR_HEAD.from_address(id(tmp_tuple))
        PyTuple_type_address = ctypes.c_void_p.in_dll(cls.lib, "PyTuple_type_address")
        PyTuple_type_address.value = c_PyTuple.ob_base.ob_type

        PyTuple_ob_item_offset = ctypes.c_size_t.in_dll(cls.lib, "PyTuple_ob_item_offset")
        PyTuple_ob_item_offset.value = getattr(btypes.PyTuple.ob_item, "offset")

        arr_of_int_pointers_t = ctypes.c_void_p*6
        cls.lib.PySequence_test.argtypes = (py_object, py_object, arr_of_int_pointers_t)
        cls.lib.PySequence_test.restype = c_bool

        arr_of_int_pt = arr_of_int_pointers_t()
        for i, val in enumerate(tmp_tuple):
            arr_of_int_pt[i] = id(val)

        if not cls.lib.PySequence_test(tmp_lst, tmp_tuple, arr_of_int_pt):
            return False

        import mathutils
        tmp_vec = mathutils.Vector((-1.0, 0.0, 1.0))
        c_PyMathutils_Vector = btypes.PyObject_HEAD.from_address(id(tmp_vec))
        c_PyMathutils_Vector_type_address = ctypes.c_void_p.in_dll(cls.lib, "c_PyMU_Vector_type_address")
        c_PyMathutils_Vector_type_address.value = c_PyMathutils_Vector.ob_type

        c_PyMathutils_Vector_size_offset = ctypes.c_size_t.in_dll(cls.lib, "c_PyMU_Vector_size_offset")
        c_PyMathutils_Vector_size_offset.value = getattr(btypes.Py_MathutilsVector.vec_num, "offset")

        c_PyMathutils_Vector_data_offset = ctypes.c_size_t.in_dll(cls.lib, "c_PyMU_Vector_data_offset")
        c_PyMathutils_Vector_data_offset.value = btypes.Py_MathutilsVector.data.offset

        cls.lib.PyMathutils_Vector_test.argtypes = (py_object, )
        cls.lib.PyMathutils_Vector_test.restype = c_bool

        if not cls.lib.PyMathutils_Vector_test(tmp_vec):
            return False

        import bmesh
        bm = bmesh.new()
        bm.faces.new([bm.verts.new(co) for co in [(1,1,1), (2,2,2), (3,3,3)]])

        f = next(iter(bm.faces))
        c_PyBM_Face = btypes.PyObject_HEAD.from_address(id(f))
        c_PyBM_Face_type_address = ctypes.c_void_p.in_dll(cls.lib, "c_PyBM_Face_type_address")
        c_PyBM_Face_type_address.value = c_PyBM_Face.ob_type

        e = f.edges[0]
        c_PyBM_Edge = btypes.PyObject_HEAD.from_address(id(e))
        c_PyBM_Edge_type_address = ctypes.c_void_p.in_dll(cls.lib, "c_PyBM_Edge_type_address")
        c_PyBM_Edge_type_address.value = c_PyBM_Edge.ob_type

        v = f.verts[0]
        c_BMVert = btypes.PyObject_HEAD.from_address(id(v))
        c_BMVert_type_address = ctypes.c_void_p.in_dll(cls.lib, "c_PyBM_Vert_type_address")
        c_BMVert_type_address.value = c_BMVert.ob_type

        crn = f.loops[0]
        c_PyBM_BMLoop = btypes.PyObject_HEAD.from_address(id(crn))
        c_PyBM_BMLoop_type_address = ctypes.c_void_p.in_dll(cls.lib, "c_PyBM_BMLoop_type_address")
        c_PyBM_BMLoop_type_address.value = c_PyBM_BMLoop.ob_type

        bm.free()

        return True

    @classmethod
    def init_py_api(cls):
        from ctypes import pythonapi as pyapi
        from ctypes import cast

        class PyAPI(ctypes.Structure):
            _fields_ = (
                ("IncRef", c_void_p),
                ("DecRef", c_void_p),

                ("List_New", c_void_p),
                ("List_SetItem", c_void_p),

                ("Tuple_New", c_void_p),
                ("Tuple_SetItem", c_void_p),

                ("PyObject_New", c_void_p),
                        )

        u_pyapi = PyAPI.in_dll(cls.lib, 'pyapi')

        u_pyapi.IncRef = cast(pyapi.Py_IncRef, c_void_p).value
        u_pyapi.DecRef = cast(pyapi.Py_DecRef, c_void_p).value

        u_pyapi.List_New = cast(pyapi.PyList_New, c_void_p).value
        u_pyapi.List_SetItem = cast(pyapi.PyList_SetItem, c_void_p).value

        u_pyapi.Tuple_New = cast(pyapi.PyTuple_New, c_void_p).value
        u_pyapi.Tuple_SetItem = cast(pyapi.PyTuple_SetItem, c_void_p).value

        u_pyapi.PyObject_New = cast(getattr(pyapi, "_PyObject_New"), c_void_p).value

        cls.lib.PyApi_test.argtypes = ()
        cls.lib.PyApi_test.restype = py_object

        assert isinstance(cls.lib.PyApi_test(), list)
        assert len(cls.lib.PyApi_test()) == 3
        assert all(isinstance(l, list) for l in cls.lib.PyApi_test())
        assert all(len(l) == 0 for l in cls.lib.PyApi_test())


        import bmesh
        from .. import utypes
        bm = bmesh.new()
        bm.faces.new([bm.verts.new(co) for co in [(1,1,1), (2,2,2), (3,3,3)]])
        bm.faces.new([bm.verts.new(co) for co in [(4,4,4), (5,5,5), (6,6,6)]])
        umesh = utypes.UMesh(bm, None, False, False, elem_mode = "FACE")

        py_faces_offset, ff = umesh.c_bm_p.contents.pdata.ensure_py_faces_and_get_offset(umesh)
        assert py_faces_offset >= 0
        for i, f in enumerate(umesh.bm.faces, start=200):
            f.index = i

        cls.lib.PyApi_bmesh_elem_test.argtypes = (POINTER(btypes.c_UMesh), c_int)
        cls.lib.PyApi_bmesh_elem_test.restype = py_object


        faces: list[bmesh.types.BMFace] = cls.lib.PyApi_bmesh_elem_test(byref(umesh.c_umesh), py_faces_offset)
        assert isinstance(faces, list)
        assert len(faces) == 2
        assert all(isinstance(f, bmesh.types.BMFace) for f in faces)
        assert set(f.index for f in faces) == {200, 201}

        umesh.ensure()
        assert faces[0].is_valid
        _incref = ff.index
        # assert umesh.bm.faces[1] is faces[1]



    @classmethod
    def init_linear_solver(cls):
        lib = cls.lib

        # LinearSolver* Solver_create(int num_rows, int num_variables, bool least_squares)
        lib.Solver_create.argtypes = (c_int, c_int, c_bool)
        lib.Solver_create.restype = c_void_p

        # void Solver_delete(LinearSolver* solver)
        lib.Solver_delete.argtypes = (c_void_p,)
        lib.Solver_delete.restype = None

        # void Solver_matrix_add(LinearSolver* solver, int row, int col, double value)
        lib.Solver_matrix_add.argtypes = (c_void_p, c_int, c_int, c_double)
        lib.Solver_matrix_add.restype = None

        # void Solver_matrix_add_angles(LinearSolver* solver, int row, double a1, double a2, double a3, int v1_id, int v2_id, int v3_id)
        lib.Solver_matrix_add_angles.argtypes = (
            c_void_p,
            c_int,
            c_double,
            c_double,
            c_double,
            c_int,
            c_int,
            c_int,
            c_double,
        )
        lib.Solver_matrix_add_angles.restype = None

        # void Solver_right_hand_side_add(LinearSolver* solver, int index, double value)
        lib.Solver_right_hand_side_add.argtypes = (c_void_p, c_int, c_double)
        lib.Solver_right_hand_side_add.restype = None

        # void Solver_lock_variable(LinearSolver* solver, int index, double value)
        lib.Solver_lock_variable.argtypes = (c_void_p, c_int, c_double)
        lib.Solver_lock_variable.restype = None

        # double Solver_variable_get(LinearSolver* solver, int index)
        lib.Solver_variable_get.argtypes = (c_void_p, c_int)
        lib.Solver_variable_get.restype = c_double

        # void Solver_variable_set(LinearSolver* solver, int index, double value)
        lib.Solver_variable_set.argtypes = (c_void_p, c_int, c_double)
        lib.Solver_variable_set.restype = None

        # bool Solver_solve(LinearSolver* solver)
        lib.Solver_solve.argtypes = (c_void_p,)
        lib.Solver_solve.restype = c_bool

    @classmethod
    def init_extract_data(cls):
        lib = cls.lib

        # void UniV_extract_data_constraints2d(
        #     UMesh *umesh,
        #     const int constr_offset,
        #     float *arr_hv,
        #     float *arr_d,
        #     int *r_tot_v,
        #     int *r_tot_h)
        #     int *r_tot_d)
        lib.UniV_extract_data_constraints2d.argtypes = (
            POINTER(btypes.c_UMesh),
            c_int,
            POINTER(c_float),
            POINTER(c_float),
            POINTER(c_int),
            POINTER(c_int),
            POINTER(c_int),
        )
        lib.UniV_extract_data_constraints2d.restype = None

        # int UniV_extract_data_seams2d(
        #     UMesh *umesh,
        #     float *r_array)

        lib.UniV_extract_data_seams2d.argtypes = (
            POINTER(btypes.c_UMesh),
            POINTER(c_float),
        )
        lib.UniV_extract_data_seams2d.restype = c_int

        # int UniV_extract_data_flipped2d(
        #     UMesh *umesh,
        #     float *r_array)

        lib.UniV_extract_data_flipped2d.argtypes = (
            POINTER(btypes.c_UMesh),
            POINTER(c_float),
        )
        lib.UniV_extract_data_flipped2d.restype = c_int


        # void UniV_extract_data_padding2d(UMesh *umesh,
        #                                  const float padding,
        #                                  float2 *tris,
        #                                  int *r_tris_size,
        #                                  float2 *r_lines,
        #                                  int *r_lines_size)

        lib.UniV_extract_data_padding2d.argtypes = (
            POINTER(btypes.c_UMesh),
            c_float,
            POINTER(c_float),
            POINTER(c_int),
            POINTER(c_float),
            POINTER(c_int),
        )
        lib.UniV_extract_data_padding2d.restype = None


        # void UniV_extract_data_non_sync_selected_3d(UMesh *umesh,
        #                                             float3 *r_points,
        #                                             int &r_points_size,
        #                                             float3 *r_lines,
        #                                             int &r_lines_size,
        #                                             float3 *r_normals,
        #                                             float3 *r_tris,
        #                                             int &r_tris_size)

        lib.UniV_extract_data_non_sync_selected_3d.argtypes = (
            POINTER(btypes.c_UMesh),
            POINTER(c_float),
            POINTER(c_int),
            POINTER(c_float),
            POINTER(c_int),
            POINTER(c_float),
            POINTER(c_int),
        )
        lib.UniV_extract_data_padding2d.restype = None

        # DLL_EXPORT int UniV_extract_data_stretch_area_2d(UMesh *umesh,
        #                                                  float2 *r_points,
        #                                                  float *r_area_ratio,
        #                                                  int *r_idx,
        #                                                  int &r_idx_size,
        #                                                  float &r_total_area_uv,
        #                                                  float &r_total_area_3d,
        #                                                  float3 input_scale)

        lib.UniV_extract_data_stretch_area_2d.argtypes = (
            POINTER(btypes.c_UMesh),
            POINTER(c_float),  # r_points
            POINTER(c_float),  # r_area_ratio

            POINTER(c_int),  # r_idx
            POINTER(c_int),  # r_idx_size

            POINTER(c_float),  # r_total_area_uv
            POINTER(c_float),  # r_total_area_3d
            btypes.vec3f,  # input_scale
        )
        lib.UniV_extract_data_padding2d.restype = c_int

        # DLL_EXPORT int UniV_extract_data_stretch_angle_2d(UMesh *umesh,
        #                                                   float2 *r_points,
        #                                                   float *r_angles_uv,
        #                                                   float *r_angles_3d,
        #
        #                                                   int *r_idx,
        #                                                   int &r_idx_size,
        #                                                   float3 input_scale)

        lib.UniV_extract_data_stretch_angle_2d.argtypes = (
            POINTER(btypes.c_UMesh),
            POINTER(c_float),  # r_points
            POINTER(c_float),  # r_angles_uv
            POINTER(c_float),  # r_angles_3d

            POINTER(c_int),  # r_idx
            POINTER(c_int),  # r_idx_size

            btypes.vec3f,  # input_scale
        )
        lib.UniV_extract_data_padding2d.restype = c_int

    @classmethod
    def init_c_umesh(cls):
        lib = cls.lib

        c_bmesh_methods = [
            "UMesh_has_full_selected_uv_faces",
            "UMesh_has_partial_selected_3d_edges",
            "UMesh_has_partial_selected_uv_faces",
            "UMesh_has_partial_selected_uv_edges",
            "UMesh_has_partial_selected_uv_verts",
            "UMesh_has_selected_uv_faces",
            "UMesh_has_selected_uv_edges",
            "UMesh_has_selected_uv_verts",
            "UMesh_has_visible_uv_faces",
        ]
        for c_method in c_bmesh_methods:
            c_umesh_method = getattr(lib, c_method)
            c_umesh_method.argtypes = (POINTER(btypes.c_UMesh), )
            c_umesh_method.restype = c_bool

        # Tag methods.
        lib.UMesh_set_corners_tag.argtypes = (POINTER(btypes.c_UMesh), c_bool)
        lib.UMesh_set_corners_tag.restype = None

        lib.UMesh_set_faces_tag.argtypes = (POINTER(btypes.c_UMesh), c_bool)
        lib.UMesh_set_faces_tag.restype = None

        lib.UMesh_set_visible_faces_tag.argtypes = (POINTER(btypes.c_UMesh), )
        lib.UMesh_set_visible_faces_tag.restype = None

        lib.UMesh_set_selected_faces_tag.argtypes = (POINTER(btypes.c_UMesh), )
        lib.UMesh_set_selected_faces_tag.restype = None

        lib.UMesh_set_non_selected_faces_tag.argtypes = (POINTER(btypes.c_UMesh), )
        lib.UMesh_set_non_selected_faces_tag.restype = None

        lib.UMesh_set_tag_by_visible_corners.argtypes = (POINTER(btypes.c_UMesh), )
        lib.UMesh_set_tag_by_visible_corners.restype = None

    @classmethod
    def init_c_island(cls):
        lib = cls.lib

        c_py_islands_methods = [
            "PyAdvIsland_is_full_face_selected", "PyAdvIsland_is_full_edge_selected", "PyAdvIsland_is_full_vert_selected",
            "PyAdvIsland_is_full_face_deselected", "PyAdvIsland_is_full_edge_deselected", "PyAdvIsland_is_full_vert_deselected",
            "PyAdvIsland_is_partial_face_selected", "PyAdvIsland_is_partial_edge_selected", "PyAdvIsland_is_partial_vert_selected",
        ]

        for c_method in c_py_islands_methods:
            c_umesh_method = getattr(lib, c_method)
            c_umesh_method.argtypes = (py_object, POINTER(btypes.c_UMesh))
            c_umesh_method.restype = c_bool

        lib.PyAdvIsland_calc_bbox.argtypes = (py_object, POINTER(btypes.c_UMesh))
        lib.PyAdvIsland_calc_bbox.restype = btypes.rctf

        lib.PyAdvIsland_move.argtypes = (py_object, POINTER(btypes.c_UMesh), btypes.vec2f)
        lib.PyAdvIsland_move.restype = c_bool

        lib.PyAdvIsland_rotate.argtypes = (py_object, POINTER(btypes.c_UMesh), c_float, btypes.vec2f, c_float)
        lib.PyAdvIsland_rotate.restype = c_bool

        lib.PyAdvIsland_rotate_simple.argtypes = (py_object, POINTER(btypes.c_UMesh), c_float, c_float)
        lib.PyAdvIsland_rotate_simple.restype = c_bool

        lib.PyAdvIsland_scale.argtypes = (py_object, POINTER(btypes.c_UMesh), btypes.vec2f, btypes.vec2f)
        lib.PyAdvIsland_scale.restype = c_bool

        lib.PyAdvIsland_scale_simple.argtypes = (py_object, POINTER(btypes.c_UMesh), btypes.vec2f)
        lib.PyAdvIsland_scale_simple.restype = c_bool

        lib.PyAdvIsland_scale_with_move.argtypes = (py_object, POINTER(btypes.c_UMesh), btypes.vec2f, btypes.vec2f, btypes.vec2f)
        lib.PyAdvIsland_scale_with_move.restype = c_bool

        lib.PyAdvIsland_has_flip_with_noflip.argtypes = (py_object, POINTER(btypes.c_UMesh))
        lib.PyAdvIsland_has_flip_with_noflip.restype = c_bool

        lib.PyAdvIsland_calc_area_uv.argtypes = (py_object, POINTER(btypes.c_UMesh))
        lib.PyAdvIsland_calc_area_uv.restype = c_float

        # float PyAdvIsland_calc_area_3d(void *py_faces,
        #                                void *py_tris,
        #                                UMesh *umesh,
        #                                const float3 scale,
        #                                bool areas_to_weight,
        #                                float *r_weight,
        #                                int &r_weight_size)
        lib.PyAdvIsland_calc_area_3d.argtypes = (py_object,
                                                 py_object,
                                                 POINTER(btypes.c_UMesh),
                                                 btypes.vec3f,
                                                 c_bool,
                                                 POINTER(c_float),
                                                 POINTER(c_int),
                                                 )
        lib.PyAdvIsland_calc_area_3d.restype = c_float

        lib.PyAdvIsland_flat_3d_coords_to_numpy.argtypes = (py_object, POINTER(c_float))
        lib.PyAdvIsland_flat_3d_coords_to_numpy.restype = None

        lib.PyAdvIsland_uv_coord_triplet_from_tris_to_numpy.argtypes = (py_object, POINTER(c_float))
        lib.PyAdvIsland_uv_coord_triplet_from_tris_to_numpy.restype = None

        lib.IslandBase_calc_iter_ex.argtypes = (POINTER(btypes.c_UMesh), c_bool, c_bool, c_int)
        lib.IslandBase_calc_iter_ex.restype = py_object

        # void List_MU_Vectors_move(void *py_list, const void *py_delta)
        lib.List_MU_Vectors_move.argtypes = (py_object, py_object)
        lib.List_MU_Vectors_move.restype = None

    @classmethod
    def init_c_utils(cls):
        lib = cls.lib

        c_py_islands_methods = [
            "PyUtils_get_filtered_selected_uv_faces", "PyUtils_get_filtered_visible_uv_faces", "PyUtils_get_filtered_unselected_uv_faces",
            "PyUtils_get_filtered_selected_uv_vert", "PyUtils_get_filtered_selected_uv_edge", "PyUtils_get_filtered_visible_uv_corners",
        ]
        for c_method in c_py_islands_methods:
            c_umesh_method = getattr(lib, c_method)
            c_umesh_method.argtypes = (POINTER(btypes.c_UMesh), c_int)
            c_umesh_method.restype = py_object


    @classmethod
    def init_c_ray(cls):
        lib = cls.lib

        # Tag methods.
        lib.CrnEdgeHit_find_nearest_crn_by_visible_faces.argtypes = (POINTER(btypes.c_CrnEdgeHit), POINTER(btypes.c_UMesh))
        lib.CrnEdgeHit_find_nearest_crn_by_visible_faces.restype = c_bool

        # void *PyCrnEdgeHit_calc_island(void *py_crn,
        #                                UMesh *umesh,
        #                                bool with_seams,
        #                                int py_faces_offset)
        lib.PyCrnEdgeHit_calc_island.argtypes = (py_object, POINTER(btypes.c_UMesh), c_bool, c_int)
        lib.PyCrnEdgeHit_calc_island.restype = py_object

class ExtractData:
    @staticmethod
    def extract_constraints_data(umesh: "utypes.UMesh", attr):
        c_umesh: btypes.c_UMesh = umesh.c_umesh
        constr_offset = ExtractData.get_constr_offset(umesh, attr)

        max_data_shape = (c_umesh.bm.contents.totloop * 2, 2)
        arr_hv = np.empty(max_data_shape, np.float32)
        arr_d = np.empty(max_data_shape, np.float32)

        tot_v_coords = c_int()
        tot_h_coords = c_int()
        tot_d_coords = c_int()

        FastAPI.lib.UniV_extract_data_constraints2d(
            byref(c_umesh),
            constr_offset,
            arr_hv.ctypes.data_as(POINTER(c_float)),
            arr_d.ctypes.data_as(POINTER(c_float)),
            byref(tot_v_coords),
            byref(tot_h_coords),
            byref(tot_d_coords),
        )

        return (
            arr_hv[: tot_v_coords.value] if tot_v_coords else [],
            # NOTE: Without a zero check, this type of slice retrieves all values from the array (horizontal).
            arr_hv[-tot_h_coords.value :] if tot_h_coords else [],
            arr_d[: tot_d_coords.value] if tot_d_coords else [],
        )

    @staticmethod
    def extract_flipped_2d_data(umesh: "utypes.UMesh"):
        c_umesh: btypes.c_UMesh = umesh.c_umesh
        total_tris = utils.poly_to_tri_count(len(umesh.bm.faces), umesh.total_corners)
        arr = np.empty((total_tris*3, 2), np.float32)

        tot_tris = FastAPI.lib.UniV_extract_data_flipped2d(byref(c_umesh), arr.ctypes.data_as(POINTER(c_float)) )
        return arr[: tot_tris*3] if tot_tris else []

    @staticmethod
    def extract_padding_2d_data(umesh: "utypes.UMesh", pad: float):
        c_umesh: btypes.c_UMesh = umesh.c_umesh
        total_tris = utils.poly_to_tri_count(len(umesh.bm.faces), umesh.total_corners)

        # Each triangle can have 3 lines, the same number of connecting lines, and each line requires 2 points.
        max_lines = ((total_tris * 3)  # Max triangle lines.
                     + (total_tris * 3))  # Max filler lines
        max_lines *= 2  # Line points.


        # Each triangle can have 6 triangles, as well as 3 triangles to fill in,
        # and each triangle requires 3 points.
        max_tris = ((total_tris * 6)  # Max tris for tris.
                    + (total_tris * 3)) # Max filler tris.
        max_tris *= 3 # Max paints for tris.

        dims = 2

        # Sometimes, on non-manifold edges with different face flips, more lines (and possibly triangles)
        # are needed, but this is a very extreme case that, in theory, should never occur when using
        # isects. Still, it’s worth keeping in mind.
        max_lines *= 2
        max_tris *= 2

        lines = np.empty((max_lines, dims), np.float32)
        tris = np.empty((max_tris, dims), np.float32)

        r_tris_size = c_int()
        r_lines_size = c_int()
        FastAPI.lib.UniV_extract_data_padding2d(byref(c_umesh),
                                                pad,
                                                tris.ctypes.data_as(POINTER(c_float)),
                                                byref(r_tris_size),
                                                lines.ctypes.data_as(POINTER(c_float)),
                                                byref(r_lines_size)

                                                           )

        # print(f"{r_tris_size = }")
        # print(f"{r_lines_size = }")
        return (
            tris[: r_tris_size.value] if r_tris_size.value else [],
            lines[: r_lines_size.value] if r_lines_size.value else [],
        )

    @staticmethod
    def extract_non_sync_select_3d_data(umesh: "utypes.UMesh"):
        c_umesh: btypes.c_UMesh = umesh.c_umesh
        total_points = umesh.total_corners * 2
        total_edges = umesh.total_corners * 4
        total_tris = utils.poly_to_tri_count(len(umesh.bm.faces), umesh.total_corners) * 3

        tris = np.empty((total_tris, 3), np.float32)
        lines = np.empty((total_edges, 3), np.float32)
        points = np.empty((total_points, 3), np.float32)

        r_tris_size = c_int()
        r_lines_size = c_int()
        r_points_size = c_int()

        FastAPI.lib.UniV_extract_data_non_sync_selected_3d(
            byref(c_umesh),
            points.ctypes.data_as(POINTER(c_float)),
            byref(r_points_size),

            lines.ctypes.data_as(POINTER(c_float)),
            byref(r_lines_size),

            tris.ctypes.data_as(POINTER(c_float)),
            byref(r_tris_size))

        return (
            points[: r_points_size.value] if r_points_size else [],
            lines[: r_lines_size.value] if r_lines_size else [],
            tris[: r_tris_size.value] if r_tris_size else [],
        )


    @staticmethod
    def extract_data_stretch_area_2d(umesh: "utypes.UMesh"):
        c_umesh: btypes.c_UMesh = umesh.c_umesh
        total_points = umesh.total_corners
        total_tris = utils.poly_to_tri_count(len(umesh.bm.faces), umesh.total_corners) * 3

        points = np.empty((total_points, 2), np.float32)
        area_aspect = np.empty(total_points, np.float32)

        r_idx = np.empty((total_tris, 3), np.int32)

        r_idx_size = c_int()

        r_total_area_uv = c_float()
        r_total_area_3d = c_float()


        scale = umesh.check_uniform_scale()
        if not scale:
            scale = (1.0, 1.0, 1.0)

        c_scale = btypes.vec3f()
        c_scale.x = scale[0]  # noqa
        c_scale.y = scale[1]  # noqa
        c_scale.z = scale[2]  # noqa

        r_points_size = FastAPI.lib.UniV_extract_data_stretch_area_2d(
            byref(c_umesh),

            points.ctypes.data_as(POINTER(c_float)),
            area_aspect.ctypes.data_as(POINTER(c_float)),

            r_idx.ctypes.data_as(POINTER(c_int)),
            byref(r_idx_size),

            byref(r_total_area_uv),
            byref(r_total_area_3d),
            c_scale
        )

        if r_points_size:
            return (
                points[: r_points_size],
                r_idx[: r_idx_size.value],
                area_aspect[: r_points_size],
                r_total_area_3d.value,
                r_total_area_uv.value
            )
        else:
            return [], [], [], 0.0, 0.0

    @staticmethod
    def extract_data_stretch_angle_2d(umesh: "utypes.UMesh"):
        c_umesh: btypes.c_UMesh = umesh.c_umesh
        total_points = umesh.total_corners
        total_tris = utils.poly_to_tri_count(len(umesh.bm.faces), umesh.total_corners) * 3

        vertices = np.empty((total_points, 2), np.float32)
        angles_uv = np.empty((total_points, 2), np.float32)
        angles_3d = np.empty(total_points, np.float32)

        r_idx = np.empty((total_tris, 3), np.int32)
        r_idx_size = c_int()

        scale = umesh.check_uniform_scale()
        if not scale:
            scale = (1.0, 1.0, 1.0)

        c_scale = btypes.vec3f()
        c_scale.x = scale[0]  # noqa
        c_scale.y = scale[1]  # noqa
        c_scale.z = scale[2]  # noqa

        r_points_size = FastAPI.lib.UniV_extract_data_stretch_angle_2d(
            byref(c_umesh),

            vertices.ctypes.data_as(POINTER(c_float)),
            angles_uv.ctypes.data_as(POINTER(c_float)),
            angles_3d.ctypes.data_as(POINTER(c_float)),

            r_idx.ctypes.data_as(POINTER(c_int)),
            byref(r_idx_size),

            c_scale
        )
        if r_points_size:
            return (
                vertices[: r_points_size],
                r_idx[: r_idx_size.value],
                angles_uv[: r_points_size],
                angles_3d[: r_points_size],
            )
        else:
            return [], [], [], []


    @staticmethod
    def extract_seams_data(umesh: "utypes.UMesh"):
        total_corners = umesh.c_bm_p.contents.totloop

        max_data_shape = (total_corners * 2, 2)
        r_array = np.empty(max_data_shape, np.float32)

        c_umesh: btypes.c_UMesh = umesh.c_umesh
        tot_coords = FastAPI.lib.UniV_extract_data_seams2d(
            byref(c_umesh), r_array.ctypes.data_as(POINTER(c_float))
        )

        return r_array[:tot_coords]


    @staticmethod
    def get_constr_offset(umesh, attr):
        py_constr_layer: btypes.BPy_BMLayerItem = btypes.BPy_BMLayerItem.get_fields_from_pyobj(attr)

        idx = py_constr_layer.index
        typ = py_constr_layer.type

        custom_data: btypes.CustomData = btypes.PyBMesh.get_fields_from_pyobj(
            umesh.bm
        ).bm.contents.edata

        assert idx >= 0  # noqa

        layer_index = custom_data.typemap[typ]
        assert layer_index != -1

        layer: btypes.CustomDataLayer = custom_data.layers[layer_index + idx]
        assert layer.type == typ
        return layer.offset


class LinearSolver:
    @classmethod
    def new(cls, num_rows: int, num_variables: int, least_squares=False):
        assert platform.system() == "Windows"
        return cls(num_rows, num_variables, least_squares)

    def __init__(self, num_rows: int, num_variables: int, least_squares: bool = False):
        self._handle = FastAPI.lib.Solver_create(num_rows, num_variables, least_squares)
        if not self._handle:
            raise RuntimeError("Failed to create native LinearSolver")
        self.num_rows = num_rows
        self.num_variables = num_variables

    def matrix_add(self, row: int, col: int, value: float) -> None:
        FastAPI.lib.Solver_matrix_add(self._handle, row, col, value)

    def matrix_add_angles(self, row: int, a1: float, a2: float, a3: float, v1_id: int, v2_id: int, v3_id: int, w: float) -> None:  # fmt: skip
        FastAPI.lib.Solver_matrix_add_angles(self._handle, row, a1, a2, a3, v1_id, v2_id, v3_id, w)

    def right_hand_side_add(self, index: int, value: float) -> None:
        FastAPI.lib.Solver_right_hand_side_add(self._handle, index, value)

    def lock_variable(self, index: int, value: float) -> None:
        FastAPI.lib.Solver_lock_variable(self._handle, index, value)

    def variable_get(self, index: int) -> float:
        return FastAPI.lib.Solver_variable_get(self._handle, index)

    def variable_set(self, index: int, value: float) -> None:
        FastAPI.lib.Solver_variable_set(self._handle, index, value)

    def solve(self) -> bool:
        return FastAPI.lib.Solver_solve(self._handle)

    def close(self) -> None:
        if self._handle:
            try:
                FastAPI.lib.Solver_delete(self._handle)
            finally:
                self._handle = None

    # context manager support
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    # ensure resource freed
    def __del__(self):
        # Destructor may be called during interpreter shutdown. Guard against exceptions.
        try:
            self.close()
        except Exception:  # noqa
            pass


import unittest


class TestExtractData(unittest.TestCase):
    @staticmethod
    def get_umesh_with_constraints_and_seams():
        import bmesh

        bm = bmesh.new()

        v1 = bm.verts.new((0, 1, 0))
        v2 = bm.verts.new((0, 0, 0))
        v3 = bm.verts.new((1, 0, 0))
        v4 = bm.verts.new((0, -1, 0))
        v5 = bm.verts.new((-1, 0, 0))
        v6 = bm.verts.new((0, 0, 1))
        v7 = bm.verts.new((0, 1, 1))

        bm.verts.index_update()

        bm.edges.new((v6, v7))  # Wire Edge

        f1 = bm.faces.new((v1, v2, v3))
        f2 = bm.faces.new((v3, v2, v4))
        f3 = bm.faces.new((v4, v2, v5))

        f4 = bm.faces.new((v2, v4, v6))

        uv = bm.loops.layers.uv.new()
        bm.faces.ensure_lookup_table()

        for crn, uv_co in zip(f1.loops, ((-1, 0), (0, 0), (0, 1))):
            crn[uv].uv = uv_co

        for crn, uv_co in zip(f2.loops, ((0, 1), (0, 0), (1, 0))):
            crn[uv].uv = uv_co

        for crn, uv_co in zip(f3.loops, ((1, 0), (0, 0), (0, -1))):
            crn[uv].uv = uv_co

        for crn, uv_co in zip(f4.loops, ((1, 0), (2, 0), (2, 1))):
            crn[uv].uv = uv_co

        V = "10"
        H = "11"
        D = "01"

        atr = bm.edges.layers.int.new("univ_constraints")
        f1.edges[0][atr] = int(H + V, 2)
        f1.edges[1][atr] = int(H + H, 2)
        f1.edges[2][atr] = int(D, 2)
        f1.edges[1].seam = True

        f2.edges[1][atr] = int(D + H + H, 2)
        f2.edges[1].seam = True

        f3.edges[1][atr] = int(D + V, 2)
        f3.edges[1].seam = True

        f4.edges[1][atr] = int(H + V + V, 2)
        f4.edges[1].seam = True

        wire_edge = next(e for e in bm.edges if e.is_wire)
        wire_edge[atr] = int(H, 2)
        wire_edge.seam = True

        u = utypes.UMesh(bm, None, is_edit_bm=False, elem_mode="FACE")
        u.sync = True

        return u, atr

    def test_extract_data_constraints(self):

        umesh, attr = self.get_umesh_with_constraints_and_seams()
        varray, harray, darray = ExtractData.extract_constraints_data(umesh, attr)

        self.assertEqual(len(varray), 6)
        self.assertEqual(len(harray), 8)

        expect_varray = [[-1, 0], [0, 0], [0, 0], [0, -1], [2, 0], [2, 1]]
        expect_harray = [[0, 0], [1, 0], [1, 0], [2, 0], [0, 0], [0, 1], [0, 1], [0, 0]]
        expect_darray = [[0, 1], [-1, 0], [1, 0], [0, 0]]

        self.assertEqual(varray.tolist(), expect_varray)
        self.assertEqual(harray.tolist(), expect_harray)
        self.assertEqual(darray.tolist(), expect_darray)

        umesh.free()

    def test_extract_data_seams(self):
        umesh, _ = self.get_umesh_with_constraints_and_seams()
        data = ExtractData.extract_seams_data(umesh)

        self.assertEqual(len(data), 14)

        expect_data = [[0,1],[0,0], [0,0],[0,1], [1,0],[2,0], [0,0],[1,0], [1,0],[0,0], [0,0],[0,-1], [2,0],[2,1]]  # fmt: skip
        self.assertEqual(data.tolist(), expect_data)

        umesh.free()

    @classmethod
    def start(cls):
        suite = unittest.TestLoader().loadTestsFromTestCase(cls)
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        result.wasSuccessful()
        return result
