/**
* Copyright (c) 2021-2026 Hailo Technologies Ltd. All rights reserved.
* Distributed under the LGPL license (https://www.gnu.org/licenses/old-licenses/lgpl-2.1.txt)
**/
#pragma once
#include <vector>
#include "hailo_objects.hpp"
#include "hailo_common.hpp"

__BEGIN_DECLS
void filter(HailoROIPtr roi);
void lprnet_nv12(HailoROIPtr roi);
__END_DECLS

// ─────────────────────────────────────────────────────────────────────────────
// AVAILABLE_CHARS — character set for lprnet_br_hailo8[l].hef
//
// 37 classes: 10 digits + 26 letters + 1 CTC blank (last entry).
// Order MUST match the model training configuration.
// Current: digits-first (standard lprnet convention).
//
// If plates decode as garbled letters, swap to letters-first:
//   'A','B',...,'Z','0','1',...,'9','-'
// ─────────────────────────────────────────────────────────────────────────────
static const std::vector<char> AVAILABLE_CHARS = {
    '0','1','2','3','4','5','6','7','8','9',
    'A','B','C','D','E','F','G','H','I','J','K','L','M',
    'N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
    '-'   // CTC blank — index 36, must be last
};
