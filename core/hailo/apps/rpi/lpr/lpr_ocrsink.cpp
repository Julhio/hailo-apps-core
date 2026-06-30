/**
 * Copyright (c) 2021-2026 Hailo Technologies Ltd. All rights reserved.
 * Distributed under the LGPL license (https://www.gnu.org/licenses/old-licenses/lgpl-2.1.txt)
 **/

#include <gst/video/video-format.h>
#include <iostream>
#include <algorithm>    // std::find
#include <cctype>       // ::isalnum, ::isalpha, ::isdigit, ::toupper
#include <unordered_map>

// Hailo includes
#include "hailo_objects.hpp"
#include "hailo_common.hpp"
#include "lpr_ocrsink.hpp"
#include "hailo_cv_singleton.hpp"
#include "hailo_tracker.hpp"
#include "image.hpp"
#include "hailomat_internal.hpp"

// Open source includes
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/core.hpp>

// General
#define MAP_LIMIT (5)              // Number of license plates to store at any time
#define PLATE_CHARS (7)            // Brazilian plates always have 7 alphanumeric characters
int singleton_map_key = 0;
const gchar *OCR_LABEL_TYPE = "ocr";
std::string tracker_name = "hailo_tracker";

// ─── Deduplication state ─────────────────────────────────────────────────────
// seen_ocr_track_ids  — tracks already committed to the HailoTracker (printed once).
// s_bad_attempts      — per-track count of OCR results with wrong plate length.
//   After BAD_ATTEMPT_LIMIT reads that fail the length check the vehicle is tagged
//   anyway, so vehicles_without_ocr stops re-submitting it indefinitely.

const int BAD_ATTEMPT_LIMIT = 5;

static std::vector<int>              seen_ocr_track_ids;
static std::unordered_map<int, int>  s_bad_attempts;


// ─────────────────────────────────────────────────────────────────────────────
// normalize_plate
//
// Strips everything except A-Z and 0-9, uppercases, and returns the result.
// No format validation — we just want the characters the model produced.
// The caller checks MIN_PLATE_CHARS / MAX_PLATE_CHARS.
// ─────────────────────────────────────────────────────────────────────────────
static std::string normalize_plate(const std::string &raw)
{
    std::string out;
    out.reserve(raw.size());
    for (unsigned char c : raw) {
        if (std::isalnum(c))
            out += (char)std::toupper(c);
    }
    return out;
}


// ─────────────────────────────────────────────────────────────────────────────
// catalog_*_mat helpers
// ─────────────────────────────────────────────────────────────────────────────

void catalog_nv12_mat(std::string text, std::vector<cv::Mat> &mat)
{
    int target_h = 114;
    int target_w = 300;
    std::vector<cv::Mat> resized_nv12_vec;
    cv::Mat resized_nv12_y_mat  = cv::Mat(target_h * 2 / 3, target_w, CV_8UC1);
    cv::Mat resized_nv12_uv_mat = cv::Mat(target_h / 3, target_w / 2, CV_8UC2);
    resized_nv12_vec.emplace_back(std::move(resized_nv12_y_mat));
    resized_nv12_vec.emplace_back(std::move(resized_nv12_uv_mat));

    resize_nv12(mat, resized_nv12_vec);

    int padded_h   = target_h + 45;
    cv::Mat padded_nv12 = cv::Mat(padded_h, target_w, CV_8UC1, cv::Scalar(0));
    int padded_y_h = padded_h * 2 / 3;
    int padded_y_w = target_w;
    int padded_uv_h = padded_h / 3;
    int padded_uv_w = target_w / 2;
    cv::Mat padded_y_mat  = cv::Mat(padded_y_h,  padded_y_w,  CV_8UC1, (char *)padded_nv12.data, padded_nv12.step);
    cv::Mat padded_uv_mat = cv::Mat(padded_uv_h, padded_uv_w, CV_8UC2,
                                    (char *)padded_nv12.data + (padded_y_h * padded_y_w), padded_nv12.step);

    cv::copyMakeBorder(resized_nv12_vec[0], padded_y_mat,  30, 0, 0, 0, cv::BORDER_CONSTANT, cv::Scalar(235));
    cv::copyMakeBorder(resized_nv12_vec[1], padded_uv_mat, 15, 0, 0, 0, cv::BORDER_CONSTANT, cv::Scalar(128, 128));

    cv::putText(padded_y_mat,  text, cv::Point(4, 24), cv::FONT_HERSHEY_SIMPLEX, 1,   cv::Scalar(65),       2);
    cv::putText(padded_uv_mat, text, cv::Point(2, 12), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(110, 255), 1);

    CVMatSingleton::GetInstance().set_mat_at_key(singleton_map_key % MAP_LIMIT, padded_nv12);
    CVMatSingleton::GetInstance().set_mat_type(HAILO_MAT_NV12);
}

void catalog_yuy2_mat(std::string text, cv::Mat &mat)
{
    cv::Mat padded_yuy2;
    cv::Mat resized_yuy2 = cv::Mat(75, 150, CV_8UC4);
    resize_yuy2(mat, resized_yuy2);

    cv::copyMakeBorder(resized_yuy2, padded_yuy2, 30, 0, 0, 0,
                       cv::BORDER_CONSTANT, cv::Scalar(235, 128, 235, 128));

    cv::Mat image_2ch = cv::Mat(padded_yuy2.rows, padded_yuy2.cols * 2,
                                CV_8UC2, (char *)padded_yuy2.data, padded_yuy2.step);
    cv::putText(image_2ch, text, cv::Point(5, 25),
                cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(81, 90, 81, 239), 2);

    CVMatSingleton::GetInstance().set_mat_at_key(singleton_map_key % MAP_LIMIT, padded_yuy2);
    CVMatSingleton::GetInstance().set_mat_type(HAILO_MAT_YUY2);
}

void catalog_rgb_mat(std::string text, cv::Mat &mat)
{
    cv::Mat resized_image, padded_image;
    cv::resize(mat, resized_image, cv::Size(300, 75), 0, 0, cv::INTER_AREA);
    cv::copyMakeBorder(resized_image, padded_image, 30, 0, 0, 0,
                       cv::BORDER_CONSTANT, cv::Scalar(255, 255, 255));
    cv::putText(padded_image, text, cv::Point(10, 25),
                cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(255, 0, 0), 2);

    CVMatSingleton::GetInstance().set_mat_at_key(singleton_map_key % MAP_LIMIT, padded_image);
    CVMatSingleton::GetInstance().set_mat_type(HAILO_MAT_RGB);
}


// ─────────────────────────────────────────────────────────────────────────────
// catalog_license_plate
// Crops directly from cv::Mat — avoids the crashing hmat->crop() call.
// ─────────────────────────────────────────────────────────────────────────────
void catalog_license_plate(std::string label, float confidence, HailoBBox license_plate_box,
                           std::shared_ptr<HailoMat> hmat, HailoROIPtr /*crop_roi*/)
{
    auto &mats = get_cv_matrices(*hmat);
    if (mats.empty()) return;

    cv::Mat &mat0 = mats[0];
    std::string text = label + " " + std::to_string((int)(confidence * 100)) + "%";

    cv::Rect rect;
    rect.x      = (int)CLAMP(license_plate_box.xmin() * mat0.cols, 0, mat0.cols);
    rect.y      = (int)CLAMP(license_plate_box.ymin() * mat0.rows, 0, mat0.rows);
    rect.width  = (int)CLAMP(license_plate_box.width()  * mat0.cols, 0, mat0.cols - rect.x);
    rect.height = (int)CLAMP(license_plate_box.height() * mat0.rows, 0, mat0.rows - rect.y);
    if (rect.width <= 0 || rect.height <= 0) return;

    switch (hmat->get_type())
    {
    case HAILO_MAT_YUY2:
    {
        cv::Mat crop = mat0(rect).clone();
        catalog_yuy2_mat(text, crop);
        break;
    }
    case HAILO_MAT_RGB:
    {
        cv::Mat crop = mat0(rect).clone();
        catalog_rgb_mat(text, crop);
        break;
    }
    case HAILO_MAT_NV12:
    {
        cv::Mat y_crop = mat0(rect).clone();
        std::vector<cv::Mat> plate_vec;
        plate_vec.push_back(y_crop);
        if (mats.size() >= 2) {
            cv::Rect uv_rect(rect.x / 2, rect.y / 2,
                             std::max(2, rect.width  / 2),
                             std::max(1, rect.height / 2));
            uv_rect.width  = std::min(uv_rect.width,  mats[1].cols - uv_rect.x);
            uv_rect.height = std::min(uv_rect.height, mats[1].rows - uv_rect.y);
            if (uv_rect.width > 0 && uv_rect.height > 0)
                plate_vec.push_back(mats[1](uv_rect).clone());
        }
        catalog_nv12_mat(text, plate_vec);
        break;
    }
    default:
    {
        cv::Mat crop = mat0(rect).clone();
        catalog_rgb_mat(text, crop);
        break;
    }
    }

    singleton_map_key++;
}


// ─────────────────────────────────────────────────────────────────────────────
// ocr_sink
//
// First valid 7-char read → commit immediately (print + tag vehicle on tracker).
// Once tagged, vehicles_without_ocr skips the vehicle → no further OCR attempts.
//
// For plates that consistently decode to a wrong length (model uncertainty):
// after BAD_ATTEMPT_LIMIT attempts the vehicle is tagged anyway so it stops
// being re-submitted to the OCR pipeline.
//
// On pipeline restart (--loop) the tracker is reset but this .so is not
// reloaded. A sudden drop in track_id signals a new run — we clear state.
// ─────────────────────────────────────────────────────────────────────────────
void ocr_sink(HailoROIPtr roi, std::shared_ptr<HailoMat> hmat)
{
    if (nullptr == roi) return;

    std::string jde_tracker_name = tracker_name + "_" + roi->get_stream_id();

    std::vector<HailoDetectionPtr> vehicle_detections = hailo_common::get_hailo_detections(roi);
    for (HailoDetectionPtr &vehicle_detection : vehicle_detections)
    {
        std::vector<HailoUniqueIDPtr> unique_ids = hailo_common::get_hailo_unique_id(vehicle_detection);
        if (unique_ids.empty()) continue;
        int track_id = unique_ids[0]->get_id();

        // Already committed — this vehicle is done
        if (std::find(seen_ocr_track_ids.begin(), seen_ocr_track_ids.end(), track_id)
                != seen_ocr_track_ids.end())
            continue;

        std::vector<HailoDetectionPtr> lp_detections = hailo_common::get_hailo_detections(vehicle_detection);
        for (HailoDetectionPtr &lp_detection : lp_detections)
        {
            std::vector<HailoClassificationPtr> classifications =
                hailo_common::get_hailo_classifications(lp_detection);
            if (classifications.empty())
                continue;  // OCR hasn't produced a result yet — leave LP for next frame

            HailoClassificationPtr cls = classifications[0];
            if (OCR_LABEL_TYPE != cls->get_classification_type()) {
                vehicle_detection->remove_object(lp_detection);
                continue;
            }

            std::string lpr_norm = normalize_plate(cls->get_label());

            if ((int)lpr_norm.length() != PLATE_CHARS)
            {
                // Wrong-length result — count bad attempts and retry
                int &bad = s_bad_attempts[track_id];
                bad++;
                if (bad >= BAD_ATTEMPT_LIMIT) {
                    // Give up: tag vehicle so vehicles_without_ocr stops re-submitting it
                    std::cout << "[OCR_LPRNET] track=" << track_id
                              << " bad-attempt limit, tagging with \""
                              << lpr_norm << "\" (len=" << lpr_norm.length() << ")" << std::endl;
                    seen_ocr_track_ids.emplace_back(track_id);
                    s_bad_attempts.erase(track_id);
                    HailoClassificationPtr ocr_cls = std::make_shared<HailoClassification>(
                        std::string(OCR_LABEL_TYPE), lpr_norm, cls->get_confidence());
                    HailoTracker::GetInstance().add_object_to_track(
                        jde_tracker_name, track_id, ocr_cls);
                    break;  // done with this vehicle
                }
                vehicle_detection->remove_object(lp_detection);
                continue;
            }

            // ── Valid 7-char plate: commit on first read ──────────────────────
            std::cout << "[OCR_LPRNET] track=" << track_id
                      << " plate=\"" << lpr_norm
                      << "\" conf=" << cls->get_confidence() << std::endl;

            HailoBBox license_plate_box = hailo_common::create_flattened_bbox(
                lp_detection->get_bbox(), lp_detection->get_scaling_bbox());

            seen_ocr_track_ids.emplace_back(track_id);
            s_bad_attempts.erase(track_id);

            HailoClassificationPtr ocr_cls = std::make_shared<HailoClassification>(
                std::string(OCR_LABEL_TYPE), lpr_norm, cls->get_confidence());
            HailoTracker::GetInstance().add_object_to_track(
                jde_tracker_name, track_id, ocr_cls);
            catalog_license_plate(lpr_norm, cls->get_confidence(),
                                  license_plate_box, hmat, lp_detection);
            break;  // done with this vehicle — exit lp_detections loop
        }
    }
}

void filter(HailoROIPtr roi, GstVideoFrame *frame)
{
    std::shared_ptr<HailoMat> hmat = get_mat_by_format(*(&frame->buffer), &frame->info, 1, 1);
    ocr_sink(roi, hmat);
}
