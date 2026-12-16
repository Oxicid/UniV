/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "bmesh.hh"

namespace blender {
void BM_mesh_elem_toolflags_ensure(BMesh *bm) {}
void BM_mesh_elem_toolflags_clear(BMesh *bm) {}

static void BM_mesh_elem_index_ensure_ex1(BMesh *bm, const char htype)
{

  // #ifndef NDEBUG
  //   BM_ELEM_INDEX_VALIDATE(bm, "Should Never Fail!", __func__);
  // #endif

  /* Simple case. */
  const char htype_needed = bm->elem_index_dirty & htype;
  if (htype_needed == 0) {
    goto finally;
  }

  if (htype & BM_VERT) {
    if ((bm->elem_index_dirty & BM_VERT)) {
      BMIter iter;
      BMElem *ele;

      int index = 0;
      BM_ITER_MESH (ele, &iter, bm, BM_VERTS_OF_MESH) {
        BM_elem_index_set(ele, index++); /* set_ok */
      }
      BLI_assert(index == bm->totvert);
    }
    else {
      // printf("%s: skipping vert index calc!\n", __func__);
    }
  }

  if (htype & BM_EDGE) {
    if ((bm->elem_index_dirty & BM_EDGE)) {
      BMIter iter;
      BMElem *ele;

      int index = 0;
      BM_ITER_MESH (ele, &iter, bm, BM_EDGES_OF_MESH) {
        BM_elem_index_set(ele, index++); /* set_ok */
      }
      BLI_assert(index == bm->totedge);
    }
    else {
      // printf("%s: skipping edge index calc!\n", __func__);
    }
  }

  if (htype & (BM_FACE | BM_LOOP)) {
    if (bm->elem_index_dirty & (BM_FACE | BM_LOOP)) {
      BMIter iter;
      BMElem *ele;

      const bool update_face = (htype & BM_FACE) && (bm->elem_index_dirty & BM_FACE);
      const bool update_loop = (htype & BM_LOOP) && (bm->elem_index_dirty & BM_LOOP);

      int index_loop = 0;
      int index = 0;

      BM_ITER_MESH (ele, &iter, bm, BM_FACES_OF_MESH) {
        if (update_face) {
          BM_elem_index_set(ele, index++); /* set_ok */
        }

        if (update_loop) {
          BMLoop *l_iter, *l_first;

          l_iter = l_first = BM_FACE_FIRST_LOOP((BMFace *)ele);
          do {
            BM_elem_index_set(l_iter, index_loop++); /* set_ok */
          } while ((l_iter = l_iter->next) != l_first);
        }
      }

      BLI_assert(!update_face || index == bm->totface);
      if (update_loop) {
        BLI_assert(!update_loop || index_loop == bm->totloop);
      }
    }
    else {
      // printf("%s: skipping face/loop index calc!\n", __func__);
    }
  }

finally:
  bm->elem_index_dirty &= ~htype;
}

extern void BM_mesh_elem_index_ensure(BMesh *bm, const char htype)
{
  BM_mesh_elem_index_ensure_ex1(bm, htype);
}

}  // namespace blender
