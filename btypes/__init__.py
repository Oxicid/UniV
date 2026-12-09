# SPDX-FileCopyrightText: 2026 Oxicid
# SPDX-License-Identifier: GPL-3.0-or-later


from ._btypes import *

class c_UMesh(ctypes.Structure):
    _fields_ = (("bm", POINTER(CBMesh)),
                ("uv", c_int),
                ("aspect", c_float),
                ("sync", c_bool),
                ("sync_valid", c_bool),
                )

