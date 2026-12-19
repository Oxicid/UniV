/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "uversion.hh"

extern "C" {

DLL_EXPORT int bversion = 5'03'00;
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

DLL_EXPORT int version()
{
  return FASTAPI_VERSION;
};
};
