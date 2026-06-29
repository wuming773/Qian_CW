#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>
#include <vector>
#include "lq_all_demo.hpp"
#include "zf_driver_delay.hpp"
#include "zf_driver_gpio.hpp"

using namespace std;
using namespace cv;
int center_x = -1;
int center_y = -1;

// ncnn GPIO 输出节点（3bit 编码）
#define ZF_GPIO_NCNN_1   "/dev/zf_gpio_ncnn_1"   // bit0 → 右转绕行 (001)
#define ZF_GPIO_NCNN_2   "/dev/zf_gpio_ncnn_2"   // bit1 → 左转绕行 (010)
#define ZF_GPIO_NCNN_3   "/dev/zf_gpio_ncnn_3"   // bit2 → 检测到红色 (100)

// 状态编码
#define NCNN_STRAIGHT       0b000   // 000: 默认直行
#define NCNN_RED_FOUND      0b100   // 100: 检测到红色
#define NCNN_RED_TURN_LEFT  0b010   // 010: 左转绕行
#define NCNN_RED_TURN_RIGHT 0b001   // 001: 右转绕行

int main(int, char**) {
    //摄像头初始化
    VideoCapture cap(0);
    if (!cap.isOpened()) {
        cerr << "无法打开摄像头！" << endl;
        return -1;
    }
    cap.set(CAP_PROP_FOURCC, VideoWriter::fourcc('M', 'J', 'P', 'G'));
    if (!cap.set(CAP_PROP_FPS, 120)) printf("设置帧率失败\n");
    if (!cap.set(CAP_PROP_AUTO_EXPOSURE, 1)) printf("关闭自动曝光失败\n");
    if (!cap.set(CAP_PROP_EXPOSURE, 100)) printf("设置曝光失败\n");
    //system_delay_ms(500);

    //NCNN模型预加载
    lq_ncnn_preload();
    cap.grab();
    // ncnn GPIO 输出对象（O_RDWR：输出模式）
    zf_driver_gpio gpio_ncnn_1(ZF_GPIO_NCNN_1, O_RDWR);
    zf_driver_gpio gpio_ncnn_2(ZF_GPIO_NCNN_2, O_RDWR);
    zf_driver_gpio gpio_ncnn_3(ZF_GPIO_NCNN_3, O_RDWR);

    // 初始全部拉低 = 000（直行状态）
    gpio_ncnn_1.set_level(0);
    gpio_ncnn_2.set_level(0);
    gpio_ncnn_3.set_level(0);

    printf("开始检测红色色块\n");

    //主循环
    Mat img_zhw, hsv, mask1, mask2, mask;

    // 投票变量
    static int weapon_votes = 0;
    static int vehicle_votes = 0;
    static int material_votes = 0;
    static int checked_frames = 0;
    const int vote_frames = 3;
    const int trigger_votes = 2;

    // 防重复触发标志
    static bool has_triggered = false;

    while (true) {
        cap.grab();
        if (!cap.retrieve(img_zhw))
        {
            std::cerr << "摄像头读取失败！" << std::endl;
            continue;
        }
        cv::Mat img_original;
        cv::flip(img_zhw, img_original, -1);
        cv::Mat disp_color_image_320 = img_original.clone();
        cv::Mat disp_color_image;
        cv::resize(img_zhw, disp_color_image, cv::Size(160, 120), 0, 0, cv::INTER_LINEAR);

        cv::Mat bgr_img = disp_color_image.clone();
        cv::flip(bgr_img, bgr_img, -1);
        cv::cvtColor(bgr_img, hsv, cv::COLOR_BGR2HSV);


        int search_x = 65;//120
        int search_y = 0;//80
        int search_w = 25;//90
        int search_h = 75;
        search_w = std::min(search_w, hsv.cols - search_x);
        search_h = std::min(search_h, hsv.rows - search_y);
        cv::Rect search_roi(search_x, search_y, search_w, search_h);
        cv::Mat hsv_roi = hsv(search_roi);

        // 红色双区间HSV阈值
        // cv::Scalar lower1(0, 100, 70);//320*240 0,25,85//
        // cv::Scalar upper1(10, 255, 255);//10,255，255
        // cv::Scalar lower2(179, 100, 70);//179,25,85
        // cv::Scalar upper2(179, 255, 255);//179,255,255
        // cv::Scalar lower1(0, 50, 100);//320*240 0,25,85//
        // cv::Scalar upper1(10, 255, 255);//10,255，255
        // cv::Scalar lower2(170, 50, 100);//179,25,85
        // cv::Scalar upper2(179, 255, 255);//179,255,255
        // cv::Scalar lower1(0, 28, 77);//320*240 0,25,85//
        // cv::Scalar upper1(14, 167, 180);//10,255，255
        // cv::Scalar lower2(170, 28, 77);//179,25,85
        // cv::Scalar upper2(179, 167, 180);//179,255,255
        cv::Scalar lower1(0, 53, 158);
        cv::Scalar upper1(8, 143, 227);
        cv::Scalar lower2(0, 53, 158);
        cv::Scalar upper2(16, 143, 227);

        cv::inRange(hsv_roi, lower1, upper1, mask1);
        cv::inRange(hsv_roi, lower2, upper2, mask2);
        cv::bitwise_or(mask1, mask2, mask);
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
        // 全局查色块
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        cv::Point center(0, 0);
        bool has_valid_red = false;
        cv::Mat roi_img;

        for (const auto& cnt : contours) {
            double area = cv::contourArea(cnt);
            //printf("面积=%f\n", area);//60
            if (area < 2) continue;
            cv::Rect rect = cv::boundingRect(cnt);
            float ratio = (rect.height == 0) ? 0 : (float)rect.width / rect.height;
            //printf("红色检测: 宽高比=%.2f\n", ratio);
            if (ratio > 1.1f && ratio < 8.0f) {
                center.x = rect.x + rect.width / 2 + search_x;
                center.y = rect.y + rect.height / 2 + search_y;
                //printf("红色检测: 中心位置=(%d,%d)\n", center.x, center.y);
                has_valid_red = true;
                //printf("有效红色！！！！！！！\n");
                break;
            }
        }

        //无红色：恢复直行状态
        if (!has_valid_red) {
            gpio_ncnn_1.set_level(0);
            gpio_ncnn_2.set_level(0);
            gpio_ncnn_3.set_level(0);

            has_triggered = false;  // 重置触发标志

            weapon_votes = 0;
            vehicle_votes = 0;
            material_votes = 0;
            checked_frames = 0;
            continue;
        }

        //
        if (!has_triggered)
        {
            gpio_ncnn_3.set_level(1);   // bit2 = 1
            gpio_ncnn_2.set_level(0);
            gpio_ncnn_1.set_level(0);
            //printf("GPIO输出: RED_FOUND (100)\n");
            //system_delay_ms(50);  // 给车端足够时间读取红色(100) 状态
        }


        //动态计算ROI尺寸roi_size = cy * factor
        const float factor = 0.70f;//0.35
        int roi_size = static_cast<int>(center.y * factor);
        roi_size = std::max(40, std::min(roi_size, 240));

        int roi_x = (center.x*2) - roi_size / 2;
        int roi_y = (center.y*2) - roi_size / 2 - 8;//7

        roi_x = std::max(0, std::min(roi_x, disp_color_image_320.cols - roi_size));
        roi_y = std::max(0, std::min(roi_y, disp_color_image_320.rows - roi_size));
        cv::Rect red_roi(roi_x, roi_y, roi_size, roi_size);
        center_x = center.x * 2;
        center_y = center.y * 2;
        // 仅当y>30时才提取ROI图像用于识别
        if (center.y > 30) {
            roi_img = disp_color_image_320(red_roi).clone();
            //cv::imwrite("/home/root/5.jpg", roi_img);
            // NCNN推理
            std::string result = lq_ncnn_photo_demo(roi_img);
            //printf("NCNN推理结果: %s\n", result.c_str());

            //从count_red_rect移植
            if (result == "Fail" || result == "NO") continue;
            checked_frames++;
            if (result == "weapon")  weapon_votes++;
            if (result == "transport") vehicle_votes++;
            if (result == "material") material_votes++;

            if (checked_frames < vote_frames) continue;

            if (!has_triggered) {
                if (weapon_votes >= trigger_votes) {
                    gpio_ncnn_3.set_level(0);
                    gpio_ncnn_2.set_level(1);   // 010
                    gpio_ncnn_1.set_level(0);
                    printf("GPIO输出:LEFT(010)\n");
                    has_triggered = true;

                } else if (vehicle_votes >= trigger_votes) {
                    gpio_ncnn_3.set_level(0);
                    gpio_ncnn_2.set_level(0);   // 000
                    gpio_ncnn_1.set_level(0);
                    printf("GPIO输出:STRAIGHT(000)\n");
                    has_triggered = true;

                } else if (material_votes >= trigger_votes) {
                    gpio_ncnn_3.set_level(0);
                    gpio_ncnn_2.set_level(0);   // 001
                    gpio_ncnn_1.set_level(1);
                    printf("GPIO输出:RIGHT(001)\n");
                    has_triggered = true;
                }
            }

            // 重置投票计数
            weapon_votes = 0;
            vehicle_votes = 0;
            material_votes = 0;
            checked_frames = 0;
        }
    }

    return 0;
}