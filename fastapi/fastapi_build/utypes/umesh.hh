/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "bmesh.hh"

#define UMESH_ITER(elem, umesh, type, iter_type) \
  for (BMIter _umesh_iter_##elem, *_umesh_iter_ptr_##elem = &_umesh_iter_##elem; \
       _umesh_iter_ptr_##elem; \
       _umesh_iter_ptr_##elem = nullptr) \
    for (type *elem = static_cast<type *>( \
             BM_iter_new(_umesh_iter_ptr_##elem, (umesh)->bm, iter_type, nullptr)); \
         elem; \
         elem = static_cast<type *>(BM_iter_step(_umesh_iter_ptr_##elem)))

#define UMESH_FACES_ITER(f, umesh) UMESH_ITER(f, umesh, BMFace, BM_FACES_OF_MESH)
#define UMESH_EDGES_ITER(e, umesh) UMESH_ITER(e, umesh, BMEdge, BM_EDGES_OF_MESH)
#define UMESH_VERTS_ITER(v, umesh) UMESH_ITER(v, umesh, BMVert, BM_VERTS_OF_MESH)

#define UMESH_ITER_ELEM(elem, data, type, iter_type) \
  for (BMIter _iter_##elem, *_iter_ptr_##elem = &_iter_##elem; _iter_ptr_##elem; \
       _iter_ptr_##elem = nullptr) \
    for (type *elem = \
             static_cast<type *>(BM_iter_new(_iter_ptr_##elem, nullptr, iter_type, data)); \
         elem; \
         elem = static_cast<type *>(BM_iter_step(_iter_ptr_##elem)))

#define FACE_CORNERS_ITER(crn, f) UMESH_ITER_ELEM(crn, f, BMLoop, BM_LOOPS_OF_FACE)
#define EDGE_CORNERS_ITER(crn, e) UMESH_ITER_ELEM(crn, e, BMLoop, BM_LOOPS_OF_EDGE)
#define VERT_CORNERS_ITER(crn, v) UMESH_ITER_ELEM(crn, v, BMLoop, BM_LOOPS_OF_VERT)

using namespace blender;

struct UMesh {
  BMesh *bm = nullptr;

  int uv = -1;
  float aspect = 1.0f;

  bool sync = true;
  bool sync_valid = false;

  const bool is_full_face_selected();
  const bool is_full_face_deselected();
};

inline const bool UMesh::is_full_face_selected()
{
  if (this->bm->totfacesel) {
    return this->bm->totfacesel == this->bm->totface;
  }
  return false;
}

inline const bool UMesh::is_full_face_deselected()
{
  return this->bm->totfacesel == 0;
}

__forceinline float2 &get_uv_co(const BMLoop *l, int uv)
{
  float *data = BM_ELEM_CD_GET_FLOAT_P(l, uv);
  return *reinterpret_cast<float2 *>(data);
}
