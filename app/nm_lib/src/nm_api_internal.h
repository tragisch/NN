/*
 * Copyright (c) 2026 @tragisch <https://github.com/tragisch>
 * SPDX-License-Identifier: MIT
 *
 * This file is part of a project licensed under the MIT License.
 * See the LICENSE file in the root directory for details.
 */

/* Shared between the files of nm_api. */
#ifndef NM_API_INTERNAL_H
#define NM_API_INTERNAL_H

#include "nm_api.h"

/* Sets the message nm_last_error() returns on this thread. */
void nm_api_set_error(const char *fmt, ...)
    __attribute__((format(printf, 1, 2)));

#endif /* NM_API_INTERNAL_H */
