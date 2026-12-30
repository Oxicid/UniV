# SPDX-FileCopyrightText: 2026 Oxicid
# SPDX-License-Identifier: GPL-3.0-or-later


from ._btypes import *

class c_UMesh(ctypes.Structure):
    _fields_ = (("bm", POINTER(CBMesh)),
                ("uv", c_int),
                ("pinuv", c_int),
                ("aspect", c_float),
                ("sync", c_bool),
                ("sync_valid", c_bool),
                ("_pad", c_char * 2),
                ("elem_mode", c_int8),

                # Legacy non-selection support.
                ("uv_vert_select", c_int),
                ("uv_edge_select", c_int),
                )

    def info(self):
        info_(self)

    if bpy.app.version >= (5, 0, 0):
        def update_offsets(self, umesh):
            uv = umesh.uv
            if uv:
                self.uv = BPy_BMLoopUV.get_uv_offset(umesh)  # noqa
    else:
        def update_offsets(self, umesh):
            uv = umesh.uv
            if uv:
                self.uv = BPy_BMLoopUV.get_uv_offset(umesh)  # noqa
                vs, es = BPy_BMLoopUV.get_legacy_select_offsets(umesh)
                self.uv_vert_select = vs  # noqa
                self.uv_edge_select = es  # noqa


class c_CrnEdgeHit(ctypes.Structure):
    _fields_ = (
        ("point", c_float*2),
        ("min_dist", c_float),
        ("crn", c_void_p),
        ("umesh", POINTER(c_UMesh)),
        ("face_idx", c_int),
        ("crn_idx", c_int)
    )

    def update_py_hit(self, py_hit, py_umesh):
        assert self.crn
        py_umesh.ensure(face=True)
        face = py_umesh.bm.faces[self.face_idx]  # TODO: Replace idx, with creating py object.
        crn = face.loops[self.crn_idx]

        py_hit.crn = crn
        py_hit.face = face
        py_hit.umesh = py_umesh
        py_hit.min_dist = float(self.min_dist)
