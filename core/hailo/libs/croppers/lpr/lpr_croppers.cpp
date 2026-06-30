/**
 * Copyright (c) 2021-2026 Hailo Technologies Ltd. All rights reserved.
 * Distributed under the LGPL license (https://www.gnu.org/licenses/old-licenses/lgpl-2.1.txt)
 **/
#include "lpr_croppers.hpp"
#include "opencv_utils.hpp"
#include <iostream>
#include <set>
#include <string>
#include <opencv2/opencv.hpp>
#include "hailomat_internal.hpp"

// Accepted vehicle labels — covers both yolov5m_vehicles ("car") and
// yolov8m_vehicles ("car", "truck", "bus", "motorcycle", "bicycle").
static const std::set<std::string> VEHICLE_LABELS = {
    "car", "truck", "bus", "motorcycle", "bicycle"
};
#define LICENSE_PLATE_LABEL "license_plate"
#define OCR_LABEL "ocr"

float quality_estimation(std::shared_ptr<HailoMat> hailo_mat, const HailoBBox &roi, const float crop_ratio)
{
    return OpenCVUtils::quality_estimation(hailo_mat, roi, crop_ratio, CROP_WIDTH_LIMIT, CROP_HEIGHT_LIMIT);
}

/**
 * @brief Returns a vector of HailoROIPtr to crop and resize.
 *        Specific to LPR pipelines, this function assumes that
 *        license plate ROIs are nested inside vehicle detection ROIs.
 *
 * @param image  - std::shared_ptr<HailoMat>
 *        The original image.
 *
 * @param roi  -  HailoROIPtr
 *        The main ROI of this picture.
 *
 * @return std::vector<HailoROIPtr>
 *         vector of ROI's to crop and resize.
 */
std::vector<HailoROIPtr> license_plate_quality_estimation(std::shared_ptr<HailoMat> image, HailoROIPtr roi)
{
    std::vector<HailoROIPtr> crop_rois;
    float variance;
    // Get all detections.
    std::vector<HailoDetectionPtr> vehicle_ptrs = hailo_common::get_hailo_detections(roi);
    for (HailoDetectionPtr &vehicle : vehicle_ptrs)
    {
        if (VEHICLE_LABELS.count(vehicle->get_label()) == 0)
            continue;
        // For each detection, check the inner detections
        std::vector<HailoDetectionPtr> license_plate_ptrs = hailo_common::get_hailo_detections(vehicle);
        for (HailoDetectionPtr &license_plate : license_plate_ptrs)
        {
            if (LICENSE_PLATE_LABEL != license_plate->get_label())
                continue;
            std::cout << "[LPR_CROPPER_DEBUG] license_plate bbox: "
                      << license_plate->get_bbox().xmin() << ", "
                      << license_plate->get_bbox().ymin() << ", "
                      << license_plate->get_bbox().width() << ", "
                      << license_plate->get_bbox().height()
                      << " scaling_bbox: "
                      << license_plate->get_scaling_bbox().xmin() << ", "
                      << license_plate->get_scaling_bbox().ymin() << ", "
                      << license_plate->get_scaling_bbox().width() << ", "
                      << license_plate->get_scaling_bbox().height()
                      << " image size: " << image->width() << "x" << image->height()
                      << std::endl;
            HailoBBox license_plate_box = hailo_common::create_flattened_bbox(license_plate->get_bbox(), license_plate->get_scaling_bbox());

            // Get the variance of the image, only add ROIs that are above threshold.
            variance = quality_estimation(image, license_plate_box, CROP_RATIO);

            if (variance >= QUALITY_THRESHOLD)
            {
                crop_rois.emplace_back(license_plate);
                static int crop_count = 0;
                if (crop_count < 10) {
                    try {
                        HailoROIPtr crop_roi = std::make_shared<HailoROI>(license_plate_box);
                        std::vector<cv::Mat> cropped_image_vec = crop_to_cv_matrices(*image, crop_roi);
                        if (!cropped_image_vec.empty() && !cropped_image_vec[0].empty()) {
                            cv::Mat bgr_image;
                            switch (image->get_type()) {
                            case HAILO_MAT_YUY2: {
                                cv::Mat cropped_image = cropped_image_vec[0];
                                cv::Mat yuy2_image = cv::Mat(cropped_image.rows, cropped_image.cols * 2, CV_8UC2, (char *)cropped_image.data, cropped_image.step);
                                cv::cvtColor(yuy2_image, bgr_image, cv::COLOR_YUV2BGR_YUY2);
                                break;
                            }
                            case HAILO_MAT_NV12: {
                                cv::Mat full_mat = cv::Mat(cropped_image_vec[0].rows + cropped_image_vec[1].rows, cropped_image_vec[0].cols, CV_8UC1);
                                memcpy(full_mat.data, cropped_image_vec[0].data, cropped_image_vec[0].rows * cropped_image_vec[0].cols);
                                memcpy(full_mat.data + cropped_image_vec[0].rows * cropped_image_vec[0].cols, cropped_image_vec[1].data, cropped_image_vec[1].rows * cropped_image_vec[1].cols);
                                cv::cvtColor(full_mat, bgr_image, cv::COLOR_YUV2BGR_NV12);
                                break;
                            }
                            default:
                                bgr_image = cropped_image_vec[0];
                                break;
                            }
                            std::string filename = "/home/rasp/hailo-LPR/crop_test_" + std::to_string(crop_count++) + ".png";
                            cv::imwrite(filename, bgr_image);
                            std::cout << "[LPR_CROPPER] Saved crop to " << filename << ", size: " << bgr_image.cols << "x" << bgr_image.rows << std::endl;
                        }
                    } catch (const std::exception &e) {
                        std::cout << "[LPR_CROPPER] Failed to save crop: " << e.what() << std::endl;
                    }
                }
            }
            else
            {
                vehicle->remove_object(license_plate); // If it is not a good license plate, then remove it!
            }
        }
    }
    return crop_rois;
}

/**
 * @brief Returns a vector of HailoROIPtr to crop and resize.
 *        Specific to LPR pipelines, this function searches if
 *        a detected vehicle has an OCR classification. If not,
 *        then it is submitted for cropping.
 *        This function also throws out car detections that are not yet
 *        fully in the image.
 *
 * @param image  - std::shared_ptr<HailoMat>
 *        The original image.
 *
 * @param roi  -  HailoROIPtr
 *        The main ROI of this picture.
 *
 * @return std::vector<HailoROIPtr>
 *         vector of ROI's to crop and resize.
 */
std::vector<HailoROIPtr> vehicles_without_ocr(std::shared_ptr<HailoMat> image, HailoROIPtr roi)
{
    std::vector<HailoROIPtr> crop_rois;
    bool has_ocr = false;
    // Get all detections.
    std::vector<HailoDetectionPtr> detections_ptrs = hailo_common::get_hailo_detections(roi);
    for (HailoDetectionPtr &detection : detections_ptrs)
    {
        HailoBBox vehicle_bbox = detection->get_bbox();
        // If the bbox is not yet in the image, then throw it out
        if ((vehicle_bbox.xmin() < 0.0) ||
            (vehicle_bbox.xmax() > 1.0) ||
            (vehicle_bbox.ymin() < 0.0) ||
            (vehicle_bbox.ymax() > 1.0))
            continue;

        int vehicle_width = vehicle_bbox.width() * image->width();
        int vehicle_height = vehicle_bbox.height() * image->height();
        if ((vehicle_width * vehicle_height) < 40000)
            continue;

        // if the bbox is above the top half of the image then throw it out
        if (vehicle_bbox.ymax() < 0.75)
            continue;

        has_ocr = false;
        // For each detection, check the classifications
        std::vector<HailoClassificationPtr> vehicle_classifications = hailo_common::get_hailo_classifications(detection);
        for (HailoClassificationPtr &classification : vehicle_classifications)
        {
            if (OCR_LABEL == classification->get_classification_type())
            {
                has_ocr = true;
                break;
            }
        }
        if (!has_ocr) {
            crop_rois.emplace_back(detection);
            static int vehicle_crop_count = 0;
            if (vehicle_crop_count < 10) {
                try {
                    HailoROIPtr crop_roi = std::make_shared<HailoROI>(vehicle_bbox);
                    std::vector<cv::Mat> cropped_image_vec = crop_to_cv_matrices(*image, crop_roi);
                    if (!cropped_image_vec.empty() && !cropped_image_vec[0].empty()) {
                        cv::Mat bgr_image;
                        switch (image->get_type()) {
                        case HAILO_MAT_YUY2: {
                            cv::Mat cropped_image = cropped_image_vec[0];
                            cv::Mat yuy2_image = cv::Mat(cropped_image.rows, cropped_image.cols * 2, CV_8UC2, (char *)cropped_image.data, cropped_image.step);
                            cv::cvtColor(yuy2_image, bgr_image, cv::COLOR_YUV2BGR_YUY2);
                            break;
                        }
                        case HAILO_MAT_NV12: {
                            cv::Mat full_mat = cv::Mat(cropped_image_vec[0].rows + cropped_image_vec[1].rows, cropped_image_vec[0].cols, CV_8UC1);
                            memcpy(full_mat.data, cropped_image_vec[0].data, cropped_image_vec[0].rows * cropped_image_vec[0].cols);
                            memcpy(full_mat.data + cropped_image_vec[0].rows * cropped_image_vec[0].cols, cropped_image_vec[1].data, cropped_image_vec[1].rows * cropped_image_vec[1].cols);
                            cv::cvtColor(full_mat, bgr_image, cv::COLOR_YUV2BGR_NV12);
                            break;
                        }
                        default:
                            bgr_image = cropped_image_vec[0];
                            break;
                        }
                        std::string filename = "/home/rasp/hailo-LPR/vehicle_test_" + std::to_string(vehicle_crop_count++) + ".png";
                        cv::imwrite(filename, bgr_image);
                        std::cout << "[LPR_CROPPER] Saved vehicle crop to " << filename << ", size: " << bgr_image.cols << "x" << bgr_image.rows << std::endl;
                    }
                } catch (const std::exception &e) {
                    std::cout << "[LPR_CROPPER] Failed to save vehicle crop: " << e.what() << std::endl;
                }
            }
        }
    }
    return crop_rois;
}
