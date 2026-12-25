/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "upython.hh"
#include "umesh.hh"

extern "C" {

DLL_EXPORT size_t Py_BM_elem_offset = 24;
DLL_EXPORT size_t PyObject_ob_type_offset = 8;
DLL_EXPORT size_t PyObject_VAR_HEAD_ob_size_offset = 16;

DLL_EXPORT void *PyList_type_address = nullptr;
DLL_EXPORT size_t PyList_ob_item_offset = 16;
DLL_EXPORT void *PyTuple_type_address = nullptr;
DLL_EXPORT size_t PyTuple_ob_item_offset = 24;

DLL_EXPORT void *c_PyMU_Vector_type_address = nullptr;
DLL_EXPORT size_t c_PyMU_Vector_size_offset = 0;
DLL_EXPORT size_t c_PyMU_Vector_data_offset = 16;

DLL_EXPORT void *c_PyBM_Vert_type_address = nullptr;
DLL_EXPORT void *c_PyBM_Edge_type_address = nullptr;
DLL_EXPORT void *c_PyBM_Face_type_address = nullptr;
DLL_EXPORT void *c_PyBM_BMLoop_type_address = nullptr;

DLL_EXPORT PyAPI pyapi;

/* Test int pointers `[-6, -5, 0, 1, 256, 257]`. */
DLL_EXPORT bool PySequence_test(void *py_list, void *py_tuple, void *expected_address[6])
{
  MutableSpan<void *> list = MutableSpan_from_PyList(py_list);
  MutableSpan<void *> tuple = MutableSpan_from_PyTuple(py_tuple);
  bool is_invalid = list.size() != tuple.size();

  assert(!is_invalid);
  if (is_invalid) {
    return false;
  }
  is_invalid = list.size() != 6;
  assert(!is_invalid);
  if (is_invalid) {
    return false;
  }

  for (int i = 0; i < 6; i++) {
    is_invalid = (list[i] != expected_address[i] or tuple[i] != expected_address[i]);
    assert(!is_invalid);
    if (is_invalid) {
      return false;
    }
  }
  return true;
}

/* Test MU_Vector `Vector((-1.0, 0.0, 1.0))`. */
DLL_EXPORT bool PyMathutils_Vector_test(void *py_mu_vector)
{
  int dimention = *reinterpret_cast<int *>(reinterpret_cast<char *>(py_mu_vector) +
                                           c_PyMU_Vector_size_offset);
  bool is_invalid = dimention != 3;
  assert(!is_invalid);
  if (is_invalid) {
    return false;
  }

  float3 *co = MU_Vector_from_py<float3>(py_mu_vector);
  is_invalid = !((*co) == float3(-1.0f, 0.0f, 1.0f));
  assert(!is_invalid);
  return !is_invalid;
}

/* Test MU_Vector `Vector((-1.0, 0.0, 1.0))`. */
DLL_EXPORT void *PyApi_test()
{
  void *lst = pyapi.List_New(int64_t(3));
  assert(UPY_get_size(lst) == 3);

  for (int i = 0; i < 3; i++) {
    void *new_lst = pyapi.List_New(0);
    assert(UPY_get_size(new_lst) == 0);
    pyapi.List_SetItem(lst, i, new_lst);
  }
  return lst;
}

DLL_EXPORT void *PyApi_bmesh_elem_test(UMesh *umesh, int py_faces_offset)
{
  assert(umesh->bm->totface == 2);
  if (umesh->bm->totface != 2) {
    return nullptr;
  }

  void *lst = pyapi.List_New(int64_t(2));
  int i = 0;
  UMESH_FACES_ITER(f, umesh)
  {
    void *py_face = UPyBMFace_CreatePyObject(umesh->bm, f, py_faces_offset);
    pyapi.List_SetItem(lst, i++, py_face);
  }
  return lst;
}
};

void *UPyBMFace_CreatePyObject(BMesh *bm, BMFace *f, int layer_offset)
{
  assert(layer_offset >= 0);
  assert(bm != nullptr);
  assert(f != nullptr);

  void **ptr = static_cast<void **>(UPOINTER_OFFSET(f->head.data, layer_offset));

  if (*ptr != nullptr) {
    void *self = *ptr;
    pyapi.IncRef(self);
    return self;
  }
  else {
    void *self = pyapi.PyObject_New(c_PyBM_Face_type_address);
    assert(self != nullptr);

    char *offset_to_bm = reinterpret_cast<char *>(self) + (Py_BM_elem_offset - sizeof(void *));
    void **py_bm_ele_bm = reinterpret_cast<void **>(offset_to_bm);
    *py_bm_ele_bm = reinterpret_cast<void *>(bm); /* Set BMesh. */

    char *offset_to_elem = reinterpret_cast<char *>(self) + Py_BM_elem_offset;
    void **py_bm_ele = reinterpret_cast<void **>(offset_to_elem);
    *py_bm_ele = reinterpret_cast<void *>(f); /* Set face. */
    *ptr = self;
    return self;
  }
}

void *UPyBMLoop_CreatePyObject(BMesh *bm, BMLoop *crn, int layer_offset)
{
  assert(layer_offset >= 0);
  assert(bm != nullptr);
  assert(crn != nullptr);

  void **ptr = static_cast<void **>(UPOINTER_OFFSET(crn->head.data, layer_offset));

  if (*ptr != nullptr) {
    void *self = *ptr;
    pyapi.IncRef(self);
    return self;
  }
  else {
    void *self = pyapi.PyObject_New(c_PyBM_BMLoop_type_address);
    assert(self != nullptr);

    char *offset_to_bm = reinterpret_cast<char *>(self) + (Py_BM_elem_offset - sizeof(void *));
    void **py_bm_ele_bm = reinterpret_cast<void **>(offset_to_bm);
    *py_bm_ele_bm = reinterpret_cast<void *>(bm); /* Set BMesh. */

    char *offset_to_elem = reinterpret_cast<char *>(self) + Py_BM_elem_offset;
    void **py_bm_ele = reinterpret_cast<void **>(offset_to_elem);
    *py_bm_ele = reinterpret_cast<void *>(crn); /* Set face. */
    *ptr = self;
    return self;
  }
};
