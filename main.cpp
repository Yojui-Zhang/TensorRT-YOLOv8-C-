#include "opencv2/opencv.hpp"
#include "yolov8_TensorRT.hpp"
#include "config.hpp"
#include <chrono>

#include <ros/ros.h>

namespace fs = ghc::filesystem;

int main(int argc, char** argv)
{
    ros::init(argc, argv, "pose_node");
    ros::NodeHandle nh;
    
    if (argc != 4) {
        fprintf(stderr, "Usage: %s [engine_path_pose] [engine_path_cls] [image_path/image_dir/video_path]\n", argv[0]);
        return -1;
    }

    // cuda:0
    cudaSetDevice(0);

    const std::string engine_file_path{argv[1]};
    char* cls_model_path = argv[2];
    const fs::path    path{argv[3]};

    std::vector<std::string> imagePathList;
    bool                     isVideo{false};

    auto yolov8 = new YOLOv8(engine_file_path, cls_model_path);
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

            // //pose
            yolov8->postprocess_pose(objs, score_thres, iou_thres, topk, num_labels);
            yolov8->draw_pose(image, res, objs, SKELETON, KPS_COLORS, LIMB_COLORS, CLASS_NAMES, CLASS_NAMES_CLASSIFY,
                                                                     num_keypoint, CLS_MODEL_WIDTH_, CLS_MODEL_HEIGHT_);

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

            // //pose
            yolov8->postprocess_pose(objs, score_thres, iou_thres, topk, num_labels);
            yolov8->draw_pose(image, res, objs, SKELETON, KPS_COLORS, LIMB_COLORS, CLASS_NAMES, CLASS_NAMES_CLASSIFY,
                                                                     num_keypoint, CLS_MODEL_WIDTH_, CLS_MODEL_HEIGHT_);
            
            auto tc = (double)std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.;
            printf("infer cost %2.4lf ms\n", tc);
            cv::imshow("result", res);
            cv::waitKey(0);
        }
    }
    ros::spinOnce();
    cv::destroyAllWindows();
    delete yolov8;
    return 0;
}
