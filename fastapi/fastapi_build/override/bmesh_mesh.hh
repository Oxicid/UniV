/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "bmesh_class.hh"

namespace blender {
void BM_mesh_elem_toolflags_ensure(BMesh *bm);
void BM_mesh_elem_toolflags_clear(BMesh *bm);
extern void BM_mesh_elem_index_ensure(BMesh *bm, const char htype);

}  // namespace blender
