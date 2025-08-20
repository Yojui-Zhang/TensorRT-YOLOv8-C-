#include "opencv2/opencv.hpp"
#include "yolov8_TensorRT.hpp"
#include "config.hpp"
#include <chrono>

namespace fs = ghc::filesystem;

int main(int argc, char** argv)
{
    if (argc != 3) {
        fprintf(stderr, "Usage: %s [engine_path] [image_path/image_dir/video_path]\n", argv[0]);
        return -1;
    }

    // cuda:0
    cudaSetDevice(0);

    const std::string engine_file_path{argv[1]};
    const fs::path    path{argv[2]};

    std::vector<std::string> imagePathList;
    bool                     isVideo{false};

    auto yolov8 = new YOLOv8(engine_file_path);
    yolov8->make_pipe(true);

    if (fs::exists(path)) {
        std::string suffix = path.extension();
        if (suffix == ".jpg" || suffix == ".jpeg" || suffix == ".png") {
            imagePathList.push_back(path);
        }
        else if (suffix == ".mp4" || suffix == ".avi" || suffix == ".m4v" || suffix == ".mpeg" || suffix == ".mov"
                 || suffix == ".mkv") {
            isVideo = true;
        }
        else {
            printf("suffix %s is wrong !!!\n", suffix.c_str());
            std::abort();
        }
    }
    else if (fs::is_directory(path)) {
        cv::glob(path.string() + "/*.jpg", imagePathList);
    }



    std::vector<Object> objs;

    cv::namedWindow("result", cv::WINDOW_AUTOSIZE);

    if (isVideo) {
        cv::VideoCapture cap(path);

        if (!cap.isOpened()) {
            printf("can not open %s\n", path.c_str());
            return -1;
        }
        while (cap.read(image)) {
            objs.clear();
            yolov8->copy_from_Mat(image, size);
            auto start = std::chrono::system_clock::now();
            yolov8->infer();
            auto end = std::chrono::system_clock::now();
// =============================================================================================================================
            // cls
            // yolov8->postprocess_classify(objs);
            // yolov8->draw_classify(image, res, objs, CLASS_NAMES);

            // // detect
            // yolov8->postprocess_detect(objs, score_thres, iou_thres, topk, num_labels);
            // yolov8->draw_objects(image, res, objs, CLASS_NAMES, COLORS);

            // //pose
            yolov8->postprocess_pose(objs, score_thres, iou_thres, topk, num_labels);
            yolov8->draw_pose(image, res, objs, SKELETON, KPS_COLORS, LIMB_COLORS, CLASS_NAMES, num_keypoint);

            // // seg
            // yolov8->postprocess_seg(objs, score_thres, iou_thres, topk, seg_channels, seg_h, seg_w);
            // yolov8->draw_seg(image, res, objs, CLASS_NAMES, COLORS, MASK_COLORS);
// =============================================================================================================================
            auto tc = (double)std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.;
            printf("infer cost %2.4lf ms\n", tc);
            cv::imshow("result", res);
            if (cv::waitKey(10) == 'q') {
                break;
            }
        }
    }
    else {
        for (auto& p : imagePathList) {
            objs.clear();
            image = cv::imread(p);
            yolov8->copy_from_Mat(image, size);
            auto start = std::chrono::system_clock::now();
            yolov8->infer();
            auto end = std::chrono::system_clock::now();
// =============================================================================================================================
            // cls
            // yolov8->postprocess_classify(objs);
            // yolov8->draw_classify(image, res, objs, CLASS_NAMES);

            // // detect
            // yolov8->postprocess_detect(objs, score_thres, iou_thres, topk, num_labels);
            // yolov8->draw_objects(image, res, objs, CLASS_NAMES, COLORS);

            // //pose
            yolov8->postprocess_pose(objs, score_thres, iou_thres, topk, num_labels);
            yolov8->draw_pose(image, res, objs, SKELETON, KPS_COLORS, LIMB_COLORS, CLASS_NAMES, num_keypoint);

            // // seg
            // yolov8->postprocess_seg(objs, score_thres, iou_thres, topk, seg_channels, seg_h, seg_w);
            // yolov8->draw_seg(image, res, objs, CLASS_NAMES, COLORS, MASK_COLORS);
// =============================================================================================================================
            auto tc = (double)std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.;
            printf("infer cost %2.4lf ms\n", tc);
            cv::imshow("result", res);
            cv::waitKey(0);
        }
    }
    cv::destroyAllWindows();
    delete yolov8;
    return 0;
}
