/**
 * Copyright (c) 2021-2026 Hailo Technologies Ltd. All rights reserved.
 * Distributed under the LGPL license (https://www.gnu.org/licenses/old-licenses/lgpl-2.1.txt)
 **/
#include <vector>
#include <numeric>
#include <sstream>

#include "xtensor/xarray.hpp"
#include "xtensor/xtensor.hpp"
#include "xtensor/xsort.hpp"
#include "common/tensors.hpp"
#include "common/math.hpp"
#include "ocr_postprocess.hpp"

#define MIN_SCORE_THRESHOLD (0.20) // confidence gate — final length check is in ocr_sink
#define MIN_CHARS (6)              // CTC decoded length must be > 6 (i.e. ≥ 7)

// ─────────────────────────────────────────────────────────────────────────────
// Character sets
// ─────────────────────────────────────────────────────────────────────────────

// lprnet.hef — original digits-only model (11 classes: 0-9 + blank)
static const std::vector<char> CHARS_LPRNET = {
    '0','1','2','3','4','5','6','7','8','9',
    '-'   // CTC blank, index 10
};

// lprnet_br_hailo8[l].hef — Brazilian alphanumeric model (37 classes)
// Digits-first order matches lprnet standard training convention.
// If plates decode as wrong characters, try letters-first order in ocr_postprocess.hpp.
static const std::vector<char> CHARS_LPRNET_BR = AVAILABLE_CHARS;

// ─────────────────────────────────────────────────────────────────────────────
// CTC decode
// ─────────────────────────────────────────────────────────────────────────────
static void OCR_postprocess(HailoROIPtr roi,
                            const char *layer_name,
                            const std::vector<char> &chars)
{
    if (!roi->has_tensors())
        return;

    HailoTensorPtr net_output = roi->get_tensor(layer_name);
    if (nullptr == net_output) {
        std::cerr << "[OCR] tensor not found: " << layer_name << std::endl;
        return;
    }

    xt::xarray<float> output_dequantize = common::get_xtensor_float(net_output);
    xt::xarray<float> prebs = xt::mean(output_dequantize, 0);  // (T, C)
    xt::xarray<int>   preb_label = xt::argmax(prebs, 1);       // argmax before softmax

    common::softmax_2D(prebs.data(), prebs.shape(0), prebs.shape(1));
    xt::xarray<float> conf_label = xt::amax(prebs, {1});

    const int blank_idx = (int)chars.size() - 1; // last entry is always the CTC blank

    std::vector<float> no_repeat_conf;
    std::ostringstream label_ss;

    int pre_idx = preb_label[0];
    if (pre_idx != blank_idx) {
        label_ss << chars[pre_idx];
        no_repeat_conf.push_back(conf_label[0]);
    }

    for (int i = 1; i < (int)preb_label.size(); i++) {
        int cur = preb_label[i];
        if (cur == pre_idx || cur == blank_idx) {
            if (cur == blank_idx)
                pre_idx = cur;
            continue;
        }
        label_ss << chars[cur];
        no_repeat_conf.push_back(conf_label[i]);
        pre_idx = cur;
    }

    if (no_repeat_conf.empty())
        return;

    float conf_mean = std::accumulate(no_repeat_conf.begin(), no_repeat_conf.end(), 0.0f)
                      / (float)no_repeat_conf.size();
    std::string label = label_ss.str();

    std::cout << "[OCR] model=" << layer_name
              << " decoded=\"" << label << "\""
              << " conf=" << conf_mean
              << " len=" << label.size() << std::endl;

    if (conf_mean >= MIN_SCORE_THRESHOLD && (int)label.size() > MIN_CHARS) {
        hailo_common::add_classification(roi, std::string("ocr"), label, conf_mean);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Entry points — auto-detect which model is loaded by tensor name
// ─────────────────────────────────────────────────────────────────────────────
void filter(HailoROIPtr roi)
{
    if (!roi->has_tensors())
        return;

    // Brazilian models: lprnet_br/avgpool1
    if (roi->get_tensor("lprnet_br/avgpool1") != nullptr)
        OCR_postprocess(roi, "lprnet_br/avgpool1", CHARS_LPRNET_BR);
    // Original model: lprnet/avgpool1
    else if (roi->get_tensor("lprnet/avgpool1") != nullptr)
        OCR_postprocess(roi, "lprnet/avgpool1", CHARS_LPRNET);
    else
        std::cerr << "[OCR] No recognised output tensor (tried lprnet_br/avgpool1, lprnet/avgpool1)" << std::endl;
}

void lprnet_nv12(HailoROIPtr roi)
{
    filter(roi);
}
