# zhw 新板 两个版本的主函数

CMakeLists.txt 不需要改，要切换版本只需复制对应代码覆盖 `main.cpp`。

---

## 版本一：UDP手动发送

懂我意思？

```cpp
#include <iostream>
#include <string>
#include "zf_driver_udp.hpp"
#include "zf_driver_delay.hpp"

int main() {
    zf_driver_udp udp;
    if (udp.init("172.20.10.14", 8888) != 0) {   //99PAI
        printf("UDP初始化失败\n");
        return -1;
    }

    std::string cmd;
    std::cout << "w=左绕  v=直行  m=右绕  q=退出" << std::endl;

    while (true) {
        std::cout << "输入指令: ";
        std::cin >> cmd;
        if (cmd == "q") break;
        if (cmd == "w" || cmd == "v" || cmd == "m") {
            udp.send_data((uint8*)cmd.c_str(), 1);
            std::cout << "已发送: " << cmd << std::endl;
        }
    }
    return 0;
}
```

---

## 版本二：GPIO 自动识别发送

适合：新板装车上，摄像头自动识别红色目标板，NCNN推理出类别，GPIO线发脉冲给旧板。

```cpp
#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>
#include <vector>
#include "lq_all_demo.hpp"
#include "zf_driver_delay.hpp"
#include "zf_driver_gpio.hpp"

using namespace std;
using namespace cv;

// ADC口改GPIO后的设备节点路径
#define ZF_GPIO_WEAPON   "/dev/zf_gpio_adc_a0"   // weapon  左绕l
#define ZF_GPIO_VEHICLE  "/dev/zf_gpio_adc_a1"   // transport  直行s
#define ZF_GPIO_MATERIAL "/dev/zf_gpio_adc_a2"   // material  右绕r

int main(int, char**) {
    //摄像头初始化
    VideoCapture cap(0);
    if (!cap.isOpened()) {
        cerr << "无法打开摄像头！" << endl;
        return -1;
    }
    cap.set(CAP_PROP_FOURCC, VideoWriter::fourcc('M', 'J', 'P', 'G'));
    if (!cap.set(CAP_PROP_FPS, 100)) printf("设置帧率失败\n");
    if (!cap.set(CAP_PROP_AUTO_EXPOSURE, 1)) printf("关闭自动曝光失败\n");
    if (!cap.set(CAP_PROP_EXPOSURE, 200)) printf("设置曝光失败\n");
    system_delay_ms(500);

    //NCNN模型预加载
    lq_ncnn_preload();
    cap.grab();
    //zf_driver_gpio，输出模式
    zf_driver_gpio gpio_weapon(ZF_GPIO_WEAPON);
    zf_driver_gpio gpio_vehicle(ZF_GPIO_VEHICLE);
    zf_driver_gpio gpio_material(ZF_GPIO_MATERIAL);
    // 初始全部拉低
    gpio_weapon.set_level(0);
    gpio_vehicle.set_level(0);
    gpio_material.set_level(0);

    printf("初始化完成，开始检测红色目标...\n");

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


        int search_x = 70;//120
        int search_y = 50;//80
        int search_w = 35;//90
        int search_h = hsv.rows - search_y;
        search_w = std::min(search_w, hsv.cols - search_x);
        search_h = std::min(search_h, hsv.rows - search_y);
        cv::Rect search_roi(search_x, search_y, search_w, search_h);
        cv::Mat hsv_roi = hsv(search_roi);

        // 红色双区间HSV阈值
        cv::Scalar lower1(0, 30, 160);//320*240 0,25,85//
        cv::Scalar upper1(50, 255, 255);//10,255，255
        cv::Scalar lower2(179, 30, 160);//179,25,85
        cv::Scalar upper2(50, 255, 255);//179,255,255

        cv::inRange(hsv_roi, lower1, upper1, mask1);
        cv::inRange(hsv_roi, lower2, upper2, mask2);
        cv::bitwise_or(mask1, mask2, mask);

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
            if (ratio > 1.0f && ratio < 4.0f) {
                center.x = rect.x + rect.width / 2 + search_x;
                center.y = rect.y + rect.height / 2 + search_y;
                //printf("红色检测: 中心位置=(%d,%d)\n", center.x, center.y);
                has_valid_red = true;
                printf("有效红色！！！！！！！\n");
                break;
            }
        }

        if (!has_valid_red) {
            // 没有红色时重置投票
            weapon_votes = 0;
            vehicle_votes = 0;
            material_votes = 0;
            checked_frames = 0;
            continue;
        }

        //动态计算ROI尺寸roi_size = cy * factor
        const float factor = 0.70f;//0.35
        int roi_size = static_cast<int>(center.y * factor);
        roi_size = std::max(40, std::min(roi_size, 240));

        int roi_x = (center.x*2) - roi_size / 2;
        int roi_y = (center.y*2) - roi_size / 2 - 4;//7

        roi_x = std::max(0, std::min(roi_x, disp_color_image_320.cols - roi_size));
        roi_y = std::max(0, std::min(roi_y, disp_color_image_320.rows - roi_size));

        // 仅当y>30时才提取ROI图像用于识别
        if (center.y > 30) {
            cv::Rect red_roi(roi_x, roi_y, roi_size, roi_size);
            roi_img = disp_color_image_320(red_roi).clone();

            // NCNN推理
            std::string result = lq_ncnn_photo_demo(roi_img);
            printf("NCNN推理结果: %s\n", result.c_str());

            //从count_red_rect移植
            if (result == "Fail" || result == "NO") continue;
            checked_frames++;
            if (result == "weapon")  weapon_votes++;
            if (result == "transport") vehicle_votes++;
            if (result == "material") material_votes++;

            if (checked_frames < vote_frames) continue;

            //GPIO输出
            if (!has_triggered) {
                if (weapon_votes >= trigger_votes) {
                    printf("GPIO输出: weapon\n");
                    gpio_weapon.set_level(1);
                    system_delay_ms(10);
                    gpio_weapon.set_level(0);
                    has_triggered = true;
                } else if (vehicle_votes >= trigger_votes) {
                    printf("GPIO输出:transport\n");
                    gpio_vehicle.set_level(1);
                    system_delay_ms(10);
                    gpio_vehicle.set_level(0);
                    has_triggered = true;
                } else if (material_votes >= trigger_votes) {
                    printf("GPIO输出:material\n");
                    gpio_material.set_level(1);
                    system_delay_ms(10);
                    gpio_material.set_level(0);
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
```
export LD_LIBRARY_PATH=/path/to/ncnn-lib:$LD_LIBRARY_PATH  

临时解决NCNN没libncnn.so.1