/* SPDX-FileCopyrightText: 2026 Oxicid
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "uversion.hh"

extern "C" {

DLL_EXPORT int bversion = 5'03'00;
DLL_EXPORT int version()
{
  return FASTAPI_VERSION;
};
};
