/**
 * PP-YOLOE-R License Plate OBB postprocessor for Hailo.
 *
 * Model: ppyoloe_r_lp_obb (hailo8l / hailo8)
 * Input:  640×640×3
 * Output: 6 tensors — 3 scales × (class_scores + OBB_params)
 *
 *   Scale 8  (80×80): ppyoloe_r_lp_obb/conv63   (NHWC 80×80×1, cls logit)
 *                     ppyoloe_r_lp_obb/concat15  (NHWC 80×80×5, OBB params)
 *   Scale 16 (40×40): ppyoloe_r_lp_obb/conv69   (NHWC 40×40×1, cls logit)
 *                     ppyoloe_r_lp_obb/concat16  (NHWC 40×40×5, OBB params)
 *   Scale 32 (20×20): ppyoloe_r_lp_obb/conv75   (FCR  20×20×1, cls logit)
 *                     ppyoloe_r_lp_obb/concat17  (FCR  20×20×5, OBB params)
 *
 * OBB param channels: [cx, cy, w, h, angle]
 *   cx, cy  – centre coordinates, normalised [0,1] (fraction of image side)
 *   w, h    – box dimensions, normalised [0,1]
 *   angle   – rotation in radians (typical range ≈ [−π/4, π/4])
 *
 * The 20×20 output tensors use FCR memory layout (channels outer, cols middle,
 * rows inner) instead of NHWC.  tensor_get() handles both.
 *
 * OBB → axis-aligned BB conversion (for downstream LPR pipeline compatibility):
 *   half_w_aabb = |cos(a)| · w/2 + |sin(a)| · h/2
 *   half_h_aabb = |sin(a)| · w/2 + |cos(a)| · h/2
 **/

#include "ppyoloe_r_lp_obb.hpp"
#include "common/nms.hpp"
#include "hailo_common.hpp"

#include <cmath>
#include <cstring>
#include <vector>
#include <string>

static const float CONF_THRESHOLD = 0.45f;
static const float NMS_IOU_THRESHOLD = 0.45f;

struct ScaleDesc {
    const char *cls_name;
    const char *box_name;
    bool fcr;   // true → FCR memory layout (20×20 tensors)
};

static const ScaleDesc SCALES[] = {
    {"ppyoloe_r_lp_obb/conv63",  "ppyoloe_r_lp_obb/concat15", false},
    {"ppyoloe_r_lp_obb/conv69",  "ppyoloe_r_lp_obb/concat16", false},
    {"ppyoloe_r_lp_obb/conv75",  "ppyoloe_r_lp_obb/concat17", true },
};

static inline float sigmoid(float x)
{
    return 1.0f / (1.0f + std::exp(-x));
}

// Access a dequantised float value from tensor at (row, col, ch).
// FCR layout (channels outermost, rows innermost):
//   flat = ch * W * H + col * H + row
// NHWC layout (channels innermost):
//   flat = row * W * C + col * C + ch
static inline float tensor_get(const float *data, uint H, uint W, uint C,
                                uint row, uint col, uint ch, bool fcr)
{
    if (fcr)
        return data[ch * W * H + col * H + row];
    else
        return data[row * W * C + col * C + ch];
}

static void decode_scale(HailoROIPtr roi, const ScaleDesc &sd,
                         std::vector<HailoDetection> &dets)
{
    auto cls_t = roi->get_tensor(sd.cls_name);
    auto box_t = roi->get_tensor(sd.box_name);
    if (!cls_t || !box_t)
        return;

    // With HAILO_FORCE_FLOAT32=1 the runtime writes float32 data to the buffer.
    const float *cls_data = reinterpret_cast<const float *>(cls_t->data());
    const float *box_data = reinterpret_cast<const float *>(box_t->data());

    const uint H  = cls_t->height();
    const uint W  = cls_t->width();
    const uint Cb = box_t->features(); // should be 5

    for (uint r = 0; r < H; ++r) {
        for (uint c = 0; c < W; ++c) {
            float logit = tensor_get(cls_data, H, W, 1, r, c, 0, sd.fcr);
            float score = sigmoid(logit);
            if (score < CONF_THRESHOLD)
                continue;

            float cx    = tensor_get(box_data, H, W, Cb, r, c, 0, sd.fcr);
            float cy    = tensor_get(box_data, H, W, Cb, r, c, 1, sd.fcr);
            float bw    = tensor_get(box_data, H, W, Cb, r, c, 2, sd.fcr);
            float bh    = tensor_get(box_data, H, W, Cb, r, c, 3, sd.fcr);
            float angle = tensor_get(box_data, H, W, Cb, r, c, 4, sd.fcr);

            // Reject degenerate boxes (coordinates look like raw logits, not normalised).
            // Values produced by the decode stage should be in [0, 1].
            if (cx < 0.0f || cx > 1.0f || cy < 0.0f || cy > 1.0f ||
                bw <= 0.0f || bw > 1.0f || bh <= 0.0f || bh > 1.0f)
                continue;

            // OBB → axis-aligned bounding box
            float ca      = std::fabs(std::cos(angle));
            float sa      = std::fabs(std::sin(angle));
            float half_w  = ca * bw * 0.5f + sa * bh * 0.5f;
            float half_h  = sa * bw * 0.5f + ca * bh * 0.5f;

            float xmin = std::max(0.0f, cx - half_w);
            float ymin = std::max(0.0f, cy - half_h);
            float w_aa = std::min(1.0f - xmin, 2.0f * half_w);
            float h_aa = std::min(1.0f - ymin, 2.0f * half_h);

            if (w_aa > 0.0f && h_aa > 0.0f)
                dets.emplace_back(HailoBBox(xmin, ymin, w_aa, h_aa),
                                  "license_plate", score);
        }
    }
}

void ppyoloe_r_lp_obb(HailoROIPtr roi)
{
    if (!roi->has_tensors())
        return;

    std::vector<HailoDetection> dets;
    dets.reserve(64);

    for (const auto &sd : SCALES)
        decode_scale(roi, sd, dets);

    common::nms(dets, NMS_IOU_THRESHOLD, true);
    hailo_common::add_detections(roi, dets);
}
