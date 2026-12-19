/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#define FASTAPI_VERSION 9
#define USE_GENERIC_UV_SYNC (bversion >= 5'00'00)
#define USE_LEGACY_NONSYNC (bversion < 5'00'00 and bversion >= 3'02'00)
#define USE_OLDEST_LEGACY_NONSYNC (bversion < 3'02'00)

#ifdef _WIN32
#  define DLL_EXPORT __declspec(dllexport)
#else
#  define DLL_EXPORT
#endif

extern "C" {

DLL_EXPORT extern int bversion;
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

DLL_EXPORT int version();
};
