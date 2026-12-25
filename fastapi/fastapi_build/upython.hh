/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "BLI_math_vector.hh"
#include "BLI_span.hh"
#include "assert.h"
#include "bmesh.hh"

#ifdef _WIN32
#  define DLL_EXPORT __declspec(dllexport)
#else
#  define DLL_EXPORT
#endif

#define UPOINTER_OFFSET(v, ofs) \
  (reinterpret_cast<std::remove_reference_t<decltype(v)>>((char *)(v) + (ofs)))

using namespace blender;

struct PyAPI {
  void (*IncRef)(void *);
  void (*DecRef)(void *);

  void *(*List_New)(int64_t);
  int (*List_SetItem)(void *, int64_t, void *);

  void *(*Tuple_New)(int64_t);
  int (*Tuple_SetItem)(void *, int64_t, void *);

  void *(*PyObject_New)(void *);
};

extern "C" {

DLL_EXPORT extern size_t Py_BM_elem_offset;
DLL_EXPORT extern size_t PyObject_ob_type_offset;
DLL_EXPORT extern size_t PyObject_VAR_HEAD_ob_size_offset;

DLL_EXPORT extern size_t PyList_ob_item_offset;
DLL_EXPORT extern void *PyList_type_address;

DLL_EXPORT extern size_t PyTuple_ob_item_offset;
DLL_EXPORT extern void *PyTuple_type_address;

DLL_EXPORT extern void *c_PyMU_Vector_type_address;
DLL_EXPORT extern size_t c_PyMU_Vector_size_offset;
DLL_EXPORT extern size_t c_PyMU_Vector_data_offset;

DLL_EXPORT extern void *c_PyBM_Vert_type_address;
DLL_EXPORT extern void *c_PyBM_Edge_type_address;
DLL_EXPORT extern void *c_PyBM_Face_type_address;
DLL_EXPORT extern void *c_PyBM_BMLoop_type_address;

DLL_EXPORT extern PyAPI pyapi;
};

template<typename T> inline T *get_elem_from_py_elem(void *py_elem)
{
  return *reinterpret_cast<T **>(reinterpret_cast<char *>(py_elem) + Py_BM_elem_offset);
}

inline int64_t UPY_get_size(void *py_var_ob)
{
  return *reinterpret_cast<int64_t *>(reinterpret_cast<char *>(py_var_ob) +
                                      PyObject_VAR_HEAD_ob_size_offset);
}

inline void *UPy_get_type_address(void *py_obj)
{
  return *reinterpret_cast<void **>(reinterpret_cast<char *>(py_obj) + PyObject_ob_type_offset);
}

inline MutableSpan<void *> MutableSpan_from_PyList(void *py_list)
{
  assert(UPy_get_type_address(py_list) == PyList_type_address);

  void **ob_item = *reinterpret_cast<void ***>(reinterpret_cast<char *>(py_list) +
                                               PyList_ob_item_offset);

  return MutableSpan(ob_item, UPY_get_size(py_list));
}

template<typename CoordT> inline CoordT *MU_Vector_from_py(void *py_mu_vector)
{
  assert(UPy_get_type_address(py_mu_vector) == c_PyMU_Vector_type_address);
  int dimention = *reinterpret_cast<int *>(reinterpret_cast<char *>(py_mu_vector) +
                                           c_PyMU_Vector_size_offset);
  assert(dimention == CoordT::type_length);
  return *reinterpret_cast<CoordT **>(reinterpret_cast<char *>(py_mu_vector) +
                                      c_PyMU_Vector_data_offset);
}

inline MutableSpan<void *> MutableSpan_from_PyTuple(void *py_tuple)
{
  assert(UPy_get_type_address(py_tuple) == PyTuple_type_address);

  void **ob_item = reinterpret_cast<void **>(reinterpret_cast<char *>(py_tuple) +
                                             PyTuple_ob_item_offset);
  return MutableSpan(ob_item, UPY_get_size(py_tuple));
}

void *UPyBMFace_CreatePyObject(BMesh *bm, BMFace *f, int layer_offset);
void *UPyBMLoop_CreatePyObject(BMesh *bm, BMLoop *crn, int layer_offset);
