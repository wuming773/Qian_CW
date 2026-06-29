// #include "img_process_app.h"
#include "VisionPipeline.h"
#include "ImgPreprocess.h"
#include "ImgLineTracker.h"
#include "ImgElementDetector.h"
#include "ImgOdometer.h"
#include "ImgCenterLine.h"
// #include "ImgYolo.h"

// #include "pid.h"
#include "pid_.h"
#include "imu.h"
#include <fstream>
#include <regex>
// #include "kalman_filter.h"
#include "key.hpp"
#include "Menu.h"
#include "GPIO.h"
#include "params.h"

#include "lq_all_demo.hpp"


#include "math.h"
#include "zf_device_imu.hpp"
#include "zf_driver_adc.hpp"
#include "zf_driver_encoder.hpp"
#include "zf_driver_gpio.hpp"
#include "zf_driver_pwm.hpp"
#include "zf_driver_delay.hpp"
#include "zf_device_ips200_fb.hpp"
#include "zf_driver_pit.hpp"
#include "zf_device_dl1x.hpp"

// region ==== TCP ====

// 另外一端的IP地址
// #define SERVER_IP "10.36.25.73"
#define SERVER_IP "172.20.10.5"
// #define SERVER_IP "192.168.8.250"
// #define SERVER_IP "10.198.47.73"

// 端口号
#define PORT 8888

// ====================== 全局设备对象定义 ======================
zf_driver_tcp_client tcp_client_dev;   // 定义TCP客户端设备对象，用于建立TCP网络连接和收发数据

#define CAM_WIDTH     160          // 按需改 160 或 320
#define CAM_HEIGHT    120          // 按需改 120 或 240
#define CAM_FPS       180
#define CAM_PATH      "/dev/video0"
#define CAM_AUTO_EXPOSURE_DISABLE 1
#define CAM_AUTO_EXPOSURE_ENABLE  3
#define CAM_DEFAULT_EXPOSURE      300

cv::VideoCapture cap;              // 直接替换 zf_device_uvc uvc_dev;

uint16* rgb_image;                     // 定义RGB图像数据指针，用于存放摄像头采集到的RGB图像首地址

uint32  read_len = 0;
uint8   recv_buff[1024];
uint8   temp_str[] = "seekfree this is tcp_client demo.\r\n";
uint8   read_str[] = "read data:\r\n";

uint32 tcp_send_wrap(const uint8 *buf, uint32 len)
{
    // 调用TCP客户端的发送数据成员函数，完成数据发送
    return tcp_client_dev.send_data(buf, len);
}

uint32 tcp_read_wrap( uint8 *buf, uint32 len)
{
    // 调用TCP客户端的读取数据成员函数，完成数据接收
    return tcp_client_dev.read_data(buf, len);
}


// 图像数据拷贝缓冲区，二维数组存储，用于存放格式转换后的摄像头图像数据，供上位机发送使用
uint16 image_copy[RESULT_ROWS][RESULT_COLS];

// endregion

// region ==== 设备文件路径定义（由设备树生成）====
#define PWM_1        "/dev/zf_device_pwm_esc_1"       // PWM设备1（可能用于电调） 负压
#define PWM_2        "/dev/zf_device_pwm_esc_2"       // PWM设备2（可能用于电调）
#define SWITCH_1        ZF_GPIO_KEY_1                 // 开关0设备
#define SWITCH_2       ZF_GPIO_KEY_2                 // 开关0设备

#define NCNN_1_PATH  "/dev/zf_gpio_ncnn_1"
#define NCNN_2_PATH  "/dev/zf_gpio_ncnn_2"
#define NCNN_3_PATH  "/dev/zf_gpio_ncnn_3"


// #define ADC_REG_PATH "/sys/bus/iio/devices/iio:device0/in_voltage7_raw"      // ADC原始值读取路径
// #define ADC_SCALE_PATH "/sys/bus/iio/devices/iio:device0/in_voltage_scale"   // ADC缩放系数路径

#define BEEP_PATH        ZF_GPIO_BEEP        // 蜂鸣器控制设备

// #define ENCODER_DIR_1_PATH           ZF_ENCODER_DIR_1
// #define ENCODER_DIR_2_PATH           ZF_ENCODER_DIR_2

#define ENCODER_QUAD_1_PATH           ZF_ENCODER_QUAD_1
#define ENCODER_QUAD_2_PATH           ZF_ENCODER_QUAD_2

#define ESC_PATH        ZF_PWM_ESC_1 // 负压

// PWM控制参数

#define MOTOR1_PWM_DUTY_MAX    (drv8701e_pwm_1_info.duty_max) // 在设备树中，设置的10000。如果要修改，需要与设备树对应。
#define MOTOR2_PWM_DUTY_MAX    (drv8701e_pwm_2_info.duty_max) // 在设备树中，设置的10000。如果要修改，需要与设备树对应。

#define MAX_DUTY           (9500)           // 最大 MAX_DUTY% 占空比

// #define MAX_DUTY        (7000)      // 最大占空比限制（单位：‰，千分比）
// 宏定义硬件参数 - 抽离为宏，方便修改，可读性强
#define BATTERY_DIV_RATIO      (11)    // 硬件分压比 (R37+R38)/R38 = 11

#define PWM_1_PATH        ZF_PWM_MOTOR_1  // 电机1 PWM调速设备
#define DIR_1_PATH        ZF_GPIO_MOTOR_1 // 电机1方向控制设备

#define PWM_2_PATH        ZF_PWM_MOTOR_2  // 电机2 PWM调速设备
#define DIR_2_PATH        ZF_GPIO_MOTOR_2 // 电机2方向控制设备

// 宏定义硬件参数 - 抽离为宏，方便修改，可读性强
#define BATTERY_DIV_RATIO      (11)    // 硬件分压比 (R37+R38)/R38 = 11

// endregion

// region  ======= 变量定义 =======

// PWM设备信息结构体实例
struct pwm_info drv8701e_pwm_1_info;   // 电机1 PWM信息    电机
struct pwm_info drv8701e_pwm_2_info;   // 电机2 PWM信息
struct pwm_info esc_info;         // PWM设备信息     负压

using namespace std;
using namespace cv;

/******图像部分参数******/
Mat img_lhc;                        // 原始图像
Mat frame, gray;
Mat img_new;                        // 处理后的图像（分辨率：188x120）
// cv::VideoCapture cap;               // 摄像头采集对象

volatile double error0;                  // 图像处理误差
// img_process_object processor;       // 图像处理器对象

/******控制部分参数******/
// 电机控制全局变量
int16 duty_left;                    // 左电机占空比
int16 duty_right;                   // 右电机占空比
float overspeed;                    // 直道加速 加在target上
float duty_left_press;              // 左电机压力相关占空比   负压
float duty_right_press;             // 右电机压力相关占空比

// 速度测量与控制
float v_left;                       // 左轮速度
float v_right;                      // 右轮速度
float encoder_left[5] = {0};              // 左编码器数据缓冲区
float encoder_right[5] = {0};             // 右编码器数据缓冲区
float v_target;                     // 目标速度
float v_target_left;                // 左轮目标速度
float v_target_right;               // 右轮目标速度
int16 corr_l;                       // 左轮修正值
int16 corr_r;                       // 右轮修正值
volatile float corr_position;              // 方向环修正值
float corr_gyroz;                   // 角速度环修正值

// 程序运行状态控制
volatile bool runFlag = false;      // 运行标志（ volatile 确保多线程可见性）
volatile bool runFlagOld = false;   // 上一次运行标志
volatile bool program_exiting = true; // 程序退出标志
uint8_t Key;                        // 按键值
uint8_t Mode;                       // 当前模式
uint8_t Mode_Old;                   // 上一次模式
uint8_t last_switch0;               // 开关0上次状态

// 编码器与位置测量
double pulse;                       // 脉冲计数
double last_total_pulse;            // 上次总脉冲数
const double encoder_step_threshold = 20.0f; //菜单编码器步进阈值

// PID控制器参数
float p_l, i_l, d_l;               // 左电机PID参数
float p_r, i_r, d_r;               // 右电机PID参数
float p_position, d_position;     // 位置环参数
float p_gyroz, d_gyroz;           // 角速度环参数

// ADC电源管理
uint16 adc_reg = 0;                // ADC原始寄存器值
float adc_scale = 0;               // ADC缩放系数
uint16 battery_vol = 0;            // 电池电压

uint16_t v_flag;                   // 电压标志
// const float k = 0.0005881488016;   // 编码器读值转换成里程数的系数
// constexpr float k = 0.0007;       // 5ms控制回调
constexpr float k = 0.0006;       // 3ms控制回调
// constexpr float k = 0.0008;    // 4ms控制回调要改里程计

constexpr float imu_k = 50; // imu为4位数
//  gyro:三轴陀螺仪
int16 imu_gyro_z;


// 行驶距离统计 辅助判断停车
double zebra_meter = 0;            // 斑马线行驶距离
double gray_meter = 0;             // 灰度行驶距离

// PID控制器对象指针
IncrementalPID* pid_left_ctrl = nullptr;   // 左电机增量式PID控制器
IncrementalPID* pid_right_ctrl = nullptr;  // 右电机增量式PID控制器
PositionPID* pid_position = nullptr;          // 方向环位置式PID控制器
GyrozPID* pid_gyroz = nullptr;          // 角速度环位置式PID控制器

// 回调控制标志位
volatile bool g_image_ready = false;   // PIT 通知主循环取图
volatile bool g_program_exit = false;

// 静态变量保存上一次的具体状态值（初始化成 0，避免启动误触发）
static int last_cross_flag = 0;
static int last_left_cirque_flag = 0;
static int last_right_cirque_flag = 0;
static int last_l_obstacle_flag = 0;
static int last_r_obstacle_flag = 0;
static int last_slope_flag = 0;
static int beep_countdown = 0;

uint8_t strategy_state = 0;     // 绕行状态 0空闲 1执行
int turn_dir = 0;               // 绕行方向

enum dl1x_device_type_enum dl1x_dev_type = NO_FIND_DEVICE;  // 设备类型，初始化为未找到


// endregion

// region ==== 类声明 ====
// TODO : 类声明，创建类
/* ---------- 创建视觉模块 ---------- */
ImgPreprocess preprocess;
ImgLineTracker lineTracker;
ImgOdometer odometer;
ImgElementDetector elementDetector(lineTracker, odometer);
ImgCenterLine centerLine(lineTracker, elementDetector);
ImgYolo yolo(lineTracker, elementDetector, odometer,centerLine);

zf_device_dl1x dl1x_dev;                       // DL1X 设备对象

// ========== 全局区域：声明 ADC 对象 ==========
// 构造函数只执行一次，打开两个文件描述符并永久复用
// zf_driver_adc battery_adc(ADC_CH7_PATH);  // 使用 ADC 通道7（电池电压）

// zf_driver_encoder encoder_dir_1(ENCODER_DIR_1_PATH);     //使用对应编码器要解开相应的系数
// zf_driver_encoder encoder_dir_2(ENCODER_DIR_2_PATH);

zf_driver_gpio ncnn_1(NCNN_1_PATH, O_RDONLY);  // 只读，输入模式
zf_driver_gpio ncnn_2(NCNN_2_PATH, O_RDONLY);
zf_driver_gpio ncnn_3(NCNN_3_PATH, O_RDONLY);

zf_driver_encoder encoder_quad_1(ENCODER_QUAD_1_PATH);  // 编码器1（左轮）
zf_driver_encoder encoder_quad_2(ENCODER_QUAD_2_PATH); // 编码器2（右轮）

zf_driver_gpio  beep(BEEP_PATH, O_RDWR);
zf_driver_gpio  gpio_switch(SWITCH_1, O_RDWR);      // 拨码开关（需要确认宏定义）

zf_device_imu imu_dev;  // 陀螺仪

zf_driver_gpio  drv8701e_dir_1(DIR_1_PATH, O_RDWR); // 电机1方向
zf_driver_gpio  drv8701e_dir_2(DIR_2_PATH, O_RDWR); // 电机2方向
zf_driver_pwm   drv8701e_pwm_1(PWM_1_PATH);              // 电机1PWM调速
zf_driver_pwm   drv8701e_pwm_2(PWM_2_PATH);              // 电机2PWM调速

zf_driver_pwm   esc_pwm(ESC_PATH); // 负压

zf_device_ips200  ips;  // 屏幕

// zf_driver_pit pit_vision;; //回调函数
zf_driver_pit pit_control;

// endregion

// 菜单导航器
auto Menu = new menuNavigator(ips);  // 将 ips200 作为参数传递给 menuNavigator 构造函数

// // TODO : ADC读取 Read_battery_vol
// void Read_battery_vol()
// {
//     adc_scale = battery_adc.get_scale();  // 读取校准系数
//
//     adc_reg = battery_adc.convert();      // 读取 ADC 原始值
//     battery_vol = adc_reg * adc_scale * BATTERY_DIV_RATIO;
//     printf("battery vol = %d\r\n", battery_vol);
// }   //读取电池电压

//  TODO :译码函数 read_ncnn_state()
inline uint8_t read_ncnn_state()
{
    // ncnn_3 是最高位，ncnn_1 是最低位，组合成 3bit 值 0~7
    uint8_t b0 = ncnn_1.get_level();  // bit0
    uint8_t b1 = ncnn_2.get_level();  // bit1
    uint8_t b2 = ncnn_3.get_level();  // bit2
    return (b2 << 2) | (b1 << 1) | b0;
}

// TODO : 编码器滤波 encoder_get()
void encoder_get()  // 编码器滤波
{
    // encoder_left[4] = encoder_left[3];
    // encoder_left[3] = encoder_left[2];
    // encoder_left[2] = encoder_left[1];
    // encoder_left[1] = encoder_left[0];
    // encoder_left[0] = static_cast<float>(encoder_quad_1.get_count());
    // v_left = (encoder_left[0]*5.0f + encoder_left[1]*4.0f + encoder_left[2]*3.0f + encoder_left[3]*2.0f + encoder_left[4])/12.0f;
    v_left =  static_cast<float>(encoder_quad_1.get_count()) * 1.25;
    // 这个地方的除数应该是15,为了统一编码器单位，改为了12

    // encoder_right[4] = encoder_right[3];
    // encoder_right[3] = encoder_right[2];
    // encoder_right[2] = encoder_right[1];
    // encoder_right[1] = encoder_right[0];
    // encoder_right[0] = static_cast<float>(-encoder_quad_2.get_count()); // 编码器位置原因前面加-号
    // v_right = (encoder_right[0]*5.0f + encoder_right[1]*4.0f + encoder_right[2]*3.0f + encoder_right[3]*2.0f + encoder_right[4])/12.0f;
    v_right = static_cast<float>(-encoder_quad_2.get_count()) * 1.25;
    encoder_quad_1.clear_count();
    encoder_quad_2.clear_count();
    odometer.total_pulse += ((fabs(v_left) + fabs(v_right)) * 0.5f * 0.05f * k);
    // odometer.total_pulse += ((v_left + v_right) * 0.5 * 0.05f * k); // 计算里程数 辅助判断图像部分
    // odometer.total_pulse += ((v_left + v_right) * 0.5 * 0.05f); // 计算里程数 辅助判断图像部分


    // printf("total_pulse = %f \n",odometer.total_pulse);
}


// TODO : 模板函数重写限幅函数 clamp
template <typename T>   //模板函数重写限幅函数
constexpr const T& clamp(const T& v, const T& lo, const T& hi)
{
    return (v < lo) ? lo : (v > hi) ? hi : v;
}


//TODO：回调函数，软件分频
void pit_callback()
{
    // auto t_start = std::chrono::high_resolution_clock::now();
    static uint32_t tick = 0;
    tick++;

    if (Mode == 1) //菜单调控模式 通过编码器来用右轮作为菜单的上下调控
    {
        v_right = -encoder_quad_2.get_count();
        pulse += v_right * 0.05f;
        if (pulse - last_total_pulse > encoder_step_threshold)
        {
            encoderUpdateUPFlag = true;
            last_total_pulse = pulse;
        }
        else if (-(pulse - last_total_pulse) > encoder_step_threshold)
        {
            encoderUpdateDownFlag = true;
            last_total_pulse = pulse;
        }
        return;   // 调参模式不往下执行电机控制
    }

    // ===== 控制环（5ms）=====
    if (program_exiting) return; //program_exiting标志位触发退出

    //region 起步防翘头
        // static uint32_t time = 0;
        // if (time < 100)
        // {
        //     pid_left_ctrl->Ki = 0.8;
        //     pid_left_ctrl->Kp = 10;
        //     pid_right_ctrl->Ki = 0.8;
        //     pid_right_ctrl->Kp = 10;
        //     time++;
        // }
        // else
        // {
        //     pid_left_ctrl->Ki = i_l;
        //     pid_left_ctrl->Kp = p_l;
        //     pid_right_ctrl->Ki = i_r;
        //     pid_right_ctrl->Kp = p_r;
        // }
    // endregion

    // if (yolo.red_turn_flag) {
    //     error0 = yolo.error1;
    //     //printf("error0=%2.1f\n", error0);
    // }
    // // endregion
    // if (yolo.brake)
    // {
    // v_target = 200;
    // }else if (yolo.red_turn_flag)
    // {
    // v_target = 200;
    // }else
    // {
    // v_target = 530;
    // }
    //
    // yolo.execute_category_strategy(); // yolo注释1

    // region ==== 角速度环计算 ====
    // float turn_penalty;  // 弯道减速,初步测试效果并不理想

     imu_gyro_z = imu_dev.get_gyro_z();

    // if (imu_gyro_z > 2000 || imu_gyro_z < -2000)
    // {
    //      turn_penalty = abs(imu_gyro_z) / imu_k;
    // }
    // else
    // {
    //     turn_penalty = 0;
    //
    // }

    // 左转imu为正数，右转imu为负数 （imu正装）

    // 双派imu反装

    // 方向误差大（弯道/急弯）→ 角速度环 Kp 增加 0.3
    pid_gyroz->Kp = (std::abs(error0) >= 15.0)
      ? (p_gyroz + 0.06f)
      : p_gyroz;

    corr_gyroz = pid_gyroz->compute(imu_gyro_z, -corr_position); //角速度环计算 方向环输出作为角速度环的输入 方向环串角速度环

    // corr_gyroz = (elementDetector.RightCirque_Flag >= 1 ||
    //               elementDetector.LeftCirque_Flag  >= 1
    //               )
    //               ? ::clamp(int(corr_gyroz), -525, 525)
    //               : corr_gyroz;

    // endregion

    //region ==== pid控制 三串级控制 ====

    encoder_get(); //编码器获取速度 赋值给v_left v_right

    // ===== ncnn 状态解码 =====
    uint8_t ncnn_code = read_ncnn_state();

    // 只在状态变化时打印，避免串口刷屏
    static uint8_t last_ncnn_code = 0xFF;
    if (ncnn_code != last_ncnn_code) {
        // //printf("ncnn_code = %d%d%d\n",
        //        (ncnn_code >> 2) & 1,
        //        (ncnn_code >> 1) & 1,
        //        ncnn_code & 1);
        // last_ncnn_code = ncnn_code;
    }

    // switch (ncnn_code)
    // {
    // case 0b000:
    //     if (strategy_state == 0)
    //     {
    //         v_target = 530;//正常速度
    //         //printf("正常正常正常\n");
    //     }break;
    // case 0b001:
    //     if (strategy_state == 0
    //         // &&
    //         // elementDetector.cross_fill_right == 0 &&
    //         // elementDetector.cross_fill_left ==0
    //         // &&
    //         // elementDetector.Cross_Flag == 0
    //         )
    //     {
    //         turn_dir = -1;
    //         v_target = 350;//减速
    //         strategy_state = 1;
    //         odometer.start(2);
    //         printf("RRRRRRRRRR\n");
    //     }break;
    // case 0b010:
    //      if (strategy_state == 0
    //     //      &&
    //     // elementDetector.cross_fill_right == 0 &&
    //     // elementDetector.cross_fill_left ==0
    //     // &&
    //     // elementDetector.Cross_Flag == 0
    //         )
    //     {
    //         turn_dir = 1;
    //         v_target = 350;//减速
    //         strategy_state = 1;
    //         odometer.start(2);
    //         printf("LLLLLLLL\n");
    //     }break;
    // case 0b011: break;
    // case 0b100:
    //      if (strategy_state == 0
    //         //  &&
    //         // elementDetector.cross_fill_right == 0 &&
    //         // elementDetector.cross_fill_left ==0
    //         // &&
    //         // elementDetector.Cross_Flag == 0
    //         )
    // {
    //     v_target = 88;//减速
    //     //printf("REDREDREDRED\n");
    // } break;
    // case 0b101: break;
    // case 0b110: break;
    // case 0b111: break;
    // }
    // yolo.execute_category_strategy();

    /* ---------- 绕行状态保存 / 恢复（仅十字） ---------- */
    static struct {
        int   cross_flag;   // 只保存十字状态
        int  left_cirque;
        int  right_cirque;
        float v_target;     // 保存进入绕行前的速度
        bool  saved;
    } pre_turn = {0,0, 0, 530.0f, false};

    static uint8_t last_strategy = 0;

    // 上升沿：刚进入绕行 → 保存并清零
    if (strategy_state == 1 && last_strategy == 0)
    {
        pre_turn.cross_flag = elementDetector.Cross_Flag;
        pre_turn.left_cirque   = elementDetector.LeftCirque_Flag;
        pre_turn.right_cirque  = elementDetector.RightCirque_Flag;
        pre_turn.v_target   = v_target;        // 补上：保存当前目标速度
        pre_turn.saved      = true;

        elementDetector.RightCirque_Flag = 0;
        elementDetector.LeftCirque_Flag  = 0;
        elementDetector.Cross_Flag = 0;        // 绕行期间屏蔽十字
    }

    // 下降沿：绕行结束 → 恢复
    else if (strategy_state == 0 && last_strategy == 1 && pre_turn.saved)
    {
        elementDetector.Cross_Flag = pre_turn.cross_flag;
        elementDetector.LeftCirque_Flag  = pre_turn.left_cirque;
        elementDetector.RightCirque_Flag = pre_turn.right_cirque;
        v_target                   = pre_turn.v_target;  // 恢复速度
        pre_turn.saved             = false;
    }
    last_strategy = strategy_state;
    /* ---------- 结束 ---------- */

    if (pid_left_ctrl && pid_right_ctrl)
    {
        //将角速度环的输出加在速度环输入的值上 角速度环串速度环
        // v_target_left  = (v_target - turn_penalty )- corr_gyroz; // 转弯减速 调imu_k这个参数
        // v_target_right = (v_target - turn_penalty )+ corr_gyroz;
        // v_target_left  = v_target - corr_gyroz;
        // v_target_right = v_target + corr_gyroz;
        // bool is_cross_or_cirque = (elementDetector.Cross_Flag > 0)
        //                || (elementDetector.LeftCirque_Flag > 0)
        //                || (elementDetector.RightCirque_Flag > 0);

        if (elementDetector.Straight_Flag )
        {
            v_target_left  = v_target  - corr_gyroz;
            v_target_right = v_target  + corr_gyroz;
        }
        else
        {
            // if (corr_gyroz > 110)
            // {
            // v_target_left  = v_target - corr_gyroz * 0.6;
            // v_target_right = v_target + corr_gyroz * 1.75;
            // }
            // else if (corr_gyroz < -110)
            // {
            // v_target_left  = v_target - corr_gyroz * 1.75;
            // v_target_right = v_target + corr_gyroz * 0.6;
            // }
            // else
            // {
                v_target_left  = v_target - corr_gyroz;
                v_target_right = v_target + corr_gyroz;
            // }
        }

        v_target_left = ::clamp(static_cast<int>(v_target_left), -1100,1100 );
        v_target_right = ::clamp(static_cast<int>(v_target_right), -1100, 1100);

        // else
        // {
        //     // 其他弯道（非十字非圆环）：弯道减速
        //     v_target_left  = (v_target - turn_penalty) - corr_gyroz;
        //     v_target_right = (v_target - turn_penalty) + corr_gyroz;
        // }

        // v_target_left = v_target ;  // 上位机调试时，忽略外层两个环
        // v_target_right = v_target ;

        //速度环的最终输出值
        corr_l = pid_left_ctrl->compute(v_target_left, v_left);
        corr_r = pid_right_ctrl->compute(v_target_right, v_right);

        // corr_l = ::clamp( static_cast<int>(corr_l), -4000, 4000);
        // corr_r = ::clamp( static_cast<int>(corr_r), -4000, 4000);

        //将速度环的最终输出值加在电机输出占空比上，实现电机的三串级控制，方向环串角速度环串速度环
        // duty_left = ::clamp(2000, -MAX_DUTY, MAX_DUTY);  // 上位机调参，开环检查编码器
        // duty_right = ::clamp(2000, -MAX_DUTY, MAX_DUTY);
        duty_left = ::clamp(duty_left + corr_l, -MAX_DUTY, MAX_DUTY);
        duty_right = ::clamp(duty_right + corr_r, -MAX_DUTY, MAX_DUTY);

        static int tick_pid = 0;
        tick_pid ++;
        if (tick_pid % 100 == 0)
        {
            printf("error0 = %f ; imu_gyro_z = %d ;imu_ v_target_left = %f ;v_target_right = %f \n",
    error0,imu_gyro_z,v_target_left,v_target_right);

            printf("duty_left = %d duty_right = %d \n",duty_left,duty_right);
        }

        // 右轮单独判断imu_gyro_z
        if(duty_right >= 0)
        {
            drv8701e_dir_1.set_level(1);  // 注意：根据实际接线确认方向
            drv8701e_pwm_1.set_duty(duty_right);
        }
        else
        {
            drv8701e_dir_1.set_level(0);
            drv8701e_pwm_1.set_duty(-duty_right);
        }

        if(duty_left >= 0)
        {
            drv8701e_dir_2.set_level(1);
            drv8701e_pwm_2.set_duty(duty_left);
        }
        else
        {
            drv8701e_dir_2.set_level(0);
            drv8701e_pwm_2.set_duty(-duty_left);
        }

    }

    //endregion

    // ===== 图像调度：每 2 个 tick（10ms）发一次信号  经行图像回调 =====
    // if (tick % 2== 0)   // 等价于 tick % 2 == 0，位运算更快
    // {
    //     if (Mode == 2 && !program_exiting && runFlag)
    //     {
    //         if (!g_image_ready)
    //         {
    //             g_image_ready = true;

                if (NO_FIND_DEVICE != dl1x_dev_type)
                {
                    dl1x_distance_raw = dl1x_dev.get_distance();
                }
    //         }
    //          // g_image_ready = false; // 关闭图像回调
    //
    //     }
    // }

    // ===== 计时打印 =====
    // auto t_end = std::chrono::high_resolution_clock::now();
    // auto us = std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start).count();
    // static int cnt = 0;
    // if (++cnt % 100 == 0)
    // {
    //     printf("pit_callback 耗时: %ld us (tick=%u)\n", us, tick);
    // }

}

// TODO : 清理函数 cleanup()
void cleanup()
{
     printf("odometer.total_pulse = %f \n",odometer.total_pulse);
     printf("Cross_Flag = %d \n",elementDetector.Cross_Flag);
     printf("RightCirque_Flag = %d  \n",elementDetector.RightCirque_Flag);
     printf("LeftCirque_Flag = %d \n",elementDetector.LeftCirque_Flag);


    // printf("v_left + v_right= %f \n",(v_left + v_right));

    printf("程序异常退出，执行清理操作\n");
    // 保存参数 将菜单修改后的参数存储回input.txt中
    if (!saveParams("input.txt"))
    {
        cout << "保存参数失败！" << endl;
    }

    // region ==== 停车操作 ====
    int max_attempts = 100; // 最多尝试 100 次，每次 5ms，大约0.5秒
    v_target_left = 0;
    v_target_right = 0;

    for (int i = 0; i < max_attempts; ++i)
    {
        // 调用一次闭环速度控制逻辑（与 pit_callback2 逻辑一致）
        encoder_get();
        if (pid_left_ctrl && pid_right_ctrl)
        {
            corr_l = pid_left_ctrl->compute(v_target_left, v_left);
            corr_r = pid_right_ctrl->compute(v_target_right, v_right);

            //将速度环的最终输出值加在电机输出占空比上，实现电机的三串级控制，方向环串角速度环串速度环
            duty_left = ::clamp(duty_left + corr_l, -MAX_DUTY, MAX_DUTY);
            duty_right = ::clamp(duty_right + corr_r, -MAX_DUTY, MAX_DUTY);

            if(duty_left >= 0)
            {
                drv8701e_dir_2.set_level(1);
                drv8701e_pwm_2.set_duty(duty_left);
            }
            else
            {
                drv8701e_dir_2.set_level(0);
                drv8701e_pwm_2.set_duty(-duty_left);
            }

            // 右轮单独判断
            if(duty_right >= 0)
            {
                drv8701e_dir_1.set_level(1);  // 注意：根据实际接线确认方向
                drv8701e_pwm_1.set_duty(duty_right);
            }
            else
            {
                drv8701e_dir_1.set_level(0);
                drv8701e_pwm_1.set_duty(-duty_right);
            }
        }

        // 如果速度已经很小就退出
        if ((abs(v_left) < 2) && (abs(v_right) < 2))
        {
            printf("速度已接近为零，提前退出闭环减速\n");
            break;
        }

        system_delay_ms(5);
    }
    // endregion ==== 停车操作结束 ====

    // 清理
    drv8701e_pwm_1.set_duty(0);
    drv8701e_pwm_2.set_duty(0);

    esc_pwm.set_duty(0);
    beep.set_level(0);   // ✅ 对象方法
    cap.release();
    odometer.total_pulse = 0;
    elementDetector.Cross_Flag = 0;
    elementDetector.LeftCirque_Flag = 0;
    elementDetector.RightCirque_Flag = 0;
    elementDetector.Straight_Flag = 0;

    pit_control.stop();

    // Read_battery_vol();         //结束程序时读取电池电压
}

// TODO : 注册Ctrl C信号 sigint_handler
void sigint_handler(int signum) //注册Ctrl C信号
{
    program_exiting = true;
    printf("收到Ctrl+C，程序即将退出\n");
    system_delay_ms(50); // 给回调线程时间处理 program_exiting
    cleanup(); // 确保清理逻辑完整执行
    exit(0);
}

// TODO: 主函数 main()
int main(int, char**) {

    // region ==== 初始化TCP客户端 ====
    //
    // if(tcp_client_dev.init(SERVER_IP, PORT) == 0)
    // {
    //     printf("tcp_client ok\r\n");
    // }
    // else
    // {
    //     printf("tcp_client error\r\n");
    //     return -1;
    // }
    //
    // // 修复核心：传入包装函数，替代原有的成员函数直接传参
    // seekfree_assistant_interface_init(tcp_send_wrap, tcp_read_wrap);



     // // ====================== 1.初始化TCP客户端，建立网络连接 ======================
     // if(tcp_client_dev.init(SERVER_IP, PORT) == 0)
     // {
     //     printf("tcp_client ok\r\n");    // TCP连接成功，串口打印成功信息
     // }
     // else
     // {
     //     printf("tcp_client error\r\n"); // TCP连接失败，串口打印错误信息
     //     return -1;                      // 连接失败直接退出程序
     // }
     //
     // // ====================== 2.初始化逐飞助手通信接口 ======================
     // // 实现上位机和下位机的TCP数据交互
     // seekfree_assistant_interface_init(tcp_send_wrap, tcp_read_wrap);
     //
     // // ====================== 3.根据边界类型，配置摄像头和边界信息 ======================
     // // 配置摄像头信息：指定摄像头类型、图像缓冲区、图像宽高
     // seekfree_assistant_camera_information_config(SEEKFREE_ASSISTANT_SCC8660, image_copy[0], RESULT_COLS, RESULT_ROWS);


    // endregion

    // 获取PWM设备信息
    drv8701e_pwm_1.get_dev_info(&drv8701e_pwm_1_info);
    drv8701e_pwm_2.get_dev_info(&drv8701e_pwm_2_info);
    esc_pwm.get_dev_info(&esc_info);
    ips.init("/dev/fb0");
    imu_dev.init();

    // DL1X(TOF) 初始化
    dl1x_dev_type = dl1x_dev.init();
    if (NO_FIND_DEVICE == dl1x_dev_type)
    {
        printf("[WARN] DL1X(TOF) 未找到，请检查硬件连接！\r\n");
        // 这里不 return，让程序继续跑，只是 TOF 数据不可用
    }
    else
    {
        printf("DL1X 初始化成功！识别到：");
        if (ZF_DEVICE_DL1A == dl1x_dev_type) printf("ZF_DEVICE_DL1A\r\n");
        else if (ZF_DEVICE_DL1B == dl1x_dev_type) printf("ZF_DEVICE_DL1B\r\n");
    }

    encoder_quad_2.clear_count();
    //  初始给编码器清零 防止累积

    // 读取参数 从input.txt文本中获取参数的赋值
    if (!readParams("input.txt"))
    {
        return 1;
    }
    // 用new创建全局PID对象
    pid_left_ctrl = new IncrementalPID(p_l, i_l, d_l);
    pid_right_ctrl = new IncrementalPID(p_r, i_r, d_r);
    pid_position = new PositionPID(p_position, d_position);
    pid_gyroz = new GyrozPID(p_gyroz, d_gyroz);

    // 引脚和imu引脚冲突了，需要用再从设备数引一个出来
    // GPIO gray_in(61);   //初始化光电管gpio口
    // gray_in.setDirection("in"); // GPIO61 作为灰度传感器输入// 设置为输入

    Menu->updateDisplay();

    // 注册清理函数
    // atexit(cleanup);
    // 注册SIGINT信号的处理函数
    signal(SIGINT, sigint_handler);
    // 创建一个定时器10ms周期，回调函数为pit_callback
    //图像周期10ms
    pit_control.init_ms(3, pit_callback);  //控制周期5ms


    // TODO: while循环
    while (1)
    {
        // region ==== tcp 阶跃 传参 ====
        //
        // if (++v_flag == 30)
        // {
        //     static const int v_table[] = {300, 0, -300, 0};
        //     static int v_idx = 0;
        //
        //     v_target = v_table[v_idx];
        //     v_idx = (v_idx + 1) % 4;
        //     v_flag = 0;
        // }
        //
        // // 写入需要发送的数据，有几个通道就写多少个数据
        // // 这里仅写入4个通道数据
        // seekfree_assistant_oscilloscope_data.data[0] = error0;
        // seekfree_assistant_oscilloscope_data.data[1] = v_target;
        // seekfree_assistant_oscilloscope_data.data[2] = v_left;
        // seekfree_assistant_oscilloscope_data.data[3] = v_right;
        // // seekfree_assistant_oscilloscope_data.data[4] = corr_l;
        // // seekfree_assistant_oscilloscope_data.data[5] = duty_left;
        // // seekfree_assistant_oscilloscope_data.data[6] = corr_gyroz;
        // // seekfree_assistant_oscilloscope_data.data[7] = imu_gyro_z;
        //
        //
        // // 设置本次需要发送几个通道的数据
        // // seekfree_assistant_oscilloscope_data.channel_num =8;
        // seekfree_assistant_oscilloscope_data.channel_num =4;
        //
        // // 这里仅发送了4个通道的数据，最大支持8通道
        // seekfree_assistant_oscilloscope_send(&seekfree_assistant_oscilloscope_data);
        //
        // system_delay_ms(20);
        // // 有可能会在逐飞助手软件上看到波形更新不够连续，这是因为使用WIFI有不确定的延迟导致的
        //
        // // 解析上位机发送过来的参数，解析后数据会存放在seekfree_assistant_oscilloscope_data数组中，可以通过在线调试的方式查看数据
        // // 例程为了方便因此写在了主循环，实际使用中推荐放到周期中断等位置，需要确保函数能够及时的被调用，调用周期不超过20ms
        // seekfree_assistant_data_analysis();
        //
        // endregion

        //
        // // ===== 新增：后台预抓取摄像头帧（非阻塞）=====
        // if (Mode == 2 && runFlag && cap.isOpened())
        // {
        //     cap.grab();   // 只通知驱动准备下一帧，不等待
        // }

        Mode_Old = Mode;
        Mode = gpio_switch.get_level() ? 2 : 1;   //   对象方法    //根据拨码开关选择模式 mode2运行 mode1调参
        runFlagOld = runFlag;

        if (Mode ^ Mode_Old)
        {
            if (Mode == 2)
            {
                printf("切换到运行模式\n");
            }
            else if (Mode == 1)
            {
                runFlag = false;
                program_exiting = true;
                printf("切换到调参模式\n");
            }
        }

        //TODO: 图像处理
      // region ==== 图像处理：不影响 PIT 节拍 ====
      //   if (g_image_ready)
      //   {
      //       g_image_ready = false;
      //       if (Mode == 2)
      //       {
      //           if (program_exiting) continue;
      //
      //           // ===== 计时开始 =====
      //           // auto t0 = std::chrono::high_resolution_clock::now();
      //
      //           if (!cap.retrieve(frame)) {
      //               continue; // 取 grab() 已经准备好的帧，不阻塞
      //           }
      //           if (frame.empty()) continue;
      //
      //           // // 原图保存（调试用，跑完删掉）Error
      //           // static bool saved_once = false;
      //           // if (!saved_once) {
      //           //     cv::imwrite("/home/root/original_cap.jpg", frame);
      //           //     saved_once = true;
      //           // }
      //
      //           // 1. 先把 frame 翻转成正向（in-place），frame 变成正向 320×240
      //           // cv::flip(frame, frame, -1);
      //           // frame.copyTo(yolo.disp_color_image_320);   // 大图给 YOLO
      //
      //           // 2. 从正向大图 resize 到 160×120，用 NEAREST 保留锐利边界
      //           cv::Mat img_120;
      //           cv::resize(frame, img_120, cv::Size(USED_COL, USED_ROW), 0, 0, cv::INTER_LINEAR);
      //           // img_120.copyTo(yolo.disp_color_image);     // 小图给 YOLO（如果需要）
      //
      //           // 3. 转灰度（img_120 已经是正向，不需要再 flip）
      //           if (img_120.channels() == 3)
      //               cvtColor(img_120, gray, COLOR_BGR2GRAY);
      //           else
      //               gray = img_120;
      //
      //           // 删掉原来这行：flip(gray, gray, -1);
      //
      //           /* ---------- 运行视觉算法 ---------- */
      //           runVisionPipeline(gray, preprocess, lineTracker, elementDetector, centerLine, yolo);
      //           // yolo.detect_red_rect();
      //
      //
      //           // if (yolo.has_valid_red) {
      //           //     cv::imwrite("/home/root/primary_image.jpg", yolo.red_roi_img);
      //           //     std::string result = lq_ncnn_photo_demo(yolo.red_roi_img);
      //           //     yolo.count_red_rect(result);
      //           // }
      //
      //           error0 = centerLine.getError();
      //
      //           bool in_cirque_state4 = (elementDetector.LeftCirque_Flag == 4 ||
      //                                    elementDetector.RightCirque_Flag == 4);
      //
      //           if (error0 > 19 && in_cirque_state4) {
      //               error0 = 19;
      //           } else if (error0 < -19 && in_cirque_state4) {
      //               error0 = -19;
      //           }
      //
      //           // printf("error0=%.2lf\n", error0);
      //
      //           // region ==== 方向环计算 ====
      //           corr_position = pid_position->compute(static_cast<float>(error0)); //方向环计算
      //
      //           pid_position->Kp = (
      //               elementDetector.RightCirque_Flag == 4
      //                               || elementDetector.RightCirque_Flag == 5
      //                               || elementDetector.LeftCirque_Flag == 4
      //                               || elementDetector.LeftCirque_Flag == 5
      //                  )
      //                 ? (p_position + Cirque_Flag_kp)
      //                 : p_position;
      //
      // //           pid_position->Kd = (elementDetector.RightCirque_Flag == 4
      // //               || elementDetector.RightCirque_Flag == 5
      // //               || elementDetector.LeftCirque_Flag == 4
      // //               || elementDetector.LeftCirque_Flag == 5
      // //  )
      // // ? (d_position - 90)
      // // : d_position;
      //
      //           pid_position->Kp = (elementDetector.Cross_Flag >= 1)
      //             ? (p_position + Cross_Flag_Kp)
      //             : p_position;
      //
      //           // endregion
      //
      //                           // 读取当前状态
      //           int cross_flag = elementDetector.Cross_Flag;
      //           int left_cirque_flag = elementDetector.LeftCirque_Flag;
      //           int right_cirque_flag = elementDetector.RightCirque_Flag;
      //           int l_obstacle_flag = elementDetector.R_Obstacle_flag;
      //           int r_obstacle_flag = elementDetector.L_Obstacle_flag;
      //           int slope_flag = elementDetector.Slope_flag;
      //
      //           // 检测状态是否发生变化：任一标志值与上次不同即触发
      //           bool state_changed = (cross_flag != last_cross_flag) ||
      //                                (left_cirque_flag != last_left_cirque_flag)||
      //                                (right_cirque_flag != last_right_cirque_flag) ||
      //                                (l_obstacle_flag != last_l_obstacle_flag ) ||
      //                                (r_obstacle_flag != last_r_obstacle_flag ) ||
      //                                    (slope_flag != last_slope_flag );
      //
      //
      //
      //
      //           if (state_changed )
      //           {
      //               beep_countdown = 20;   // 根据 PIT 周期调整：5ms 周期 → 100ms；10ms 周期 → 改为 10
      //
      //               // 原图保存（调试用，跑完删掉）Error
      //               if (elementDetector.LeftCirque_Flag == 2  || elementDetector.RightCirque_Flag == 2)
      //               {
      //                   cv::imwrite("/home/root/original_cap.jpg", preprocess.getIPMImage());
      //               }
      //               if ( elementDetector.LeftCirque_Flag == 4 || elementDetector.RightCirque_Flag == 4)
      //               {
      //                   cv::imwrite("/home/root/original_cap4.jpg", preprocess.getIPMImage());
      //               }
      //               if (elementDetector.LeftCirque_Flag == 5 || elementDetector.RightCirque_Flag == 5)
      //               {
      //                   cv::imwrite("/home/root/original_cap5.jpg", preprocess.getIPMImage());
      //               }
      //               if (elementDetector.LeftCirque_Flag == 6 || elementDetector.RightCirque_Flag == 6)
      //               {
      //                   cv::imwrite("/home/root/original_cap6.jpg", preprocess.getIPMImage());
      //               }
      //               if (elementDetector.Cross_Flag == 4)
      //               {
      //                   cv::imwrite("/home/root/original_capc.jpg", preprocess.getIPMImage());
      //               }
      //               if (elementDetector.Cross_Flag == 1)
      //               {
      //                   cv::imwrite("/home/root/original_capc1.jpg", preprocess.getIPMImage());
      //               }
      //               if (elementDetector.Cross_Flag == 5)
      //               {
      //                   cv::imwrite("/home/root/original_capc5.jpg", preprocess.getIPMImage());
      //               }
      //               if (elementDetector.Slope_flag)
      //               {
      //                   cv::imwrite("/home/root/original_caps.jpg", preprocess.getIPMImage());
      //               }
      //               if (elementDetector.R_Obstacle_flag || elementDetector.L_Obstacle_flag)
      //               {
      //                   cv::imwrite("/home/root/original_capo.jpg", preprocess.getIPMImage());
      //               }
      //           }
      //
      //           // 倒计时期间响，到 0 自动关闭
      //           if (beep_countdown > 0)
      //           {
      //               beep.set_level(1);
      //               beep_countdown--;
      //           }
      //           else
      //           {
      //               beep.set_level(0);
      //           }
      //
      //           // printf("Cross_Flag = %d, LeftCirque_Flag = %d\n", cross_flag, left_cirque_flag);
      //
      //           // 保存本次状态供下次比较
      //           last_cross_flag = cross_flag;
      //           last_left_cirque_flag = left_cirque_flag;
      //           last_right_cirque_flag = right_cirque_flag;
      //           last_r_obstacle_flag = r_obstacle_flag;
      //           last_l_obstacle_flag = l_obstacle_flag;
      //           last_slope_flag = slope_flag;
      //
      //           // IPS没有注释会导致车摆
      //         //   // region ===== IPS 显示逆透视图像（带边线信息）=====
      //         //
      //         //   cv::Mat ipm_img_raw = preprocess.getIPMImage();
      //         //   cv::Mat ipm_display;
      //         //   cv::flip(ipm_img_raw, ipm_display, -1);
      //         //
      //         //   if (!ipm_display.empty() && ipm_display.isContinuous())
      //         //   {
      //         //       const uint8_t* l_ipm = lineTracker.l_border_;
      //         //       const uint8_t* r_ipm = lineTracker.r_border_;
      //         //
      //         //       // 前瞻点做 180° 镜像
      //         //       int aim_x_flipped = RESULT_COLS - 1 - centerLine.points_test_X;
      //         //       int aim_y_flipped = RESULT_ROWS - 1 - centerLine.points_test_Y;
      //         //
      //         //       // 构造 RGB565 图像到 image_copy 缓冲区（单层循环）
      //         //       for (int y = 0; y < RESULT_ROWS; ++y)
      //         //       {
      //         //           const uint8_t* src_row = ipm_display.ptr<uint8_t>(y);
      //         //           uint16_t* dst_row = image_copy[y];
      //         //
      //         //           // 翻转后第 y 行 对应 原始边线第 (RESULT_ROWS-1-y) 行
      //         //           int src_y = RESULT_ROWS - 1 - y;
      //         //           uint8_t lx_orig = l_ipm[src_y];
      //         //           uint8_t rx_orig = r_ipm[src_y];
      //         //
      //         //           // 边线 x 坐标也做水平镜像（255 保持无效）
      //         //           uint8_t lx = (lx_orig != 255) ? (RESULT_COLS - 1 - lx_orig) : 255;
      //         //           uint8_t rx = (rx_orig != 255) ? (RESULT_COLS - 1 - rx_orig) : 255;
      //         //
      //         //           for (int x = 0; x < RESULT_COLS; ++x)
      //         //           {
      //         //               uint16_t rgb565;
      //         //
      //         //               // ---------- 优先级1：前瞻点（蓝色 5×5）----------
      //         //               if (abs(x - aim_x_flipped) <= 2 && abs(y - aim_y_flipped) <= 2)
      //         //               {
      //         //                   rgb565 = 0x001F;          // 蓝色
      //         //               }
      //         //               // ---------- 优先级2：左边界（红色，线宽 3）----------
      //         //               else if (lx != 255 && abs(x - lx) <= 1)
      //         //               {
      //         //                   rgb565 = 0xF800;          // 红色
      //         //               }
      //         //               // ---------- 优先级3：右边界（绿色，线宽 3）----------
      //         //               else if (rx != 255 && abs(x - rx) <= 1)
      //         //               {
      //         //                   rgb565 = 0x07E0;          // 绿色
      //         //               }
      //         //               // ---------- 优先级4：背景（灰度转 RGB565）----------
      //         //               else
      //         //               {
      //         //                   uint8_t g = src_row[x];
      //         //                   rgb565 = ((g >> 3) << 11) | ((g >> 2) << 5) | (g >> 3);
      //         //               }
      //         //
      //         //               // 字节序交换（IPS 通常需要大端 RGB565）
      //         //               dst_row[x] = ((rgb565 & 0xFF) << 8) | ((rgb565 & 0xFF00) >> 8);
      //         //           }
      //         //       }
      //         //
      //         //       ips.show_string( 0 , 16*2, "LeftCirque_Flag");                            // 显示字符串
      //         //       ips.show_string( 0 , 16*3, "line_detect_center");                            // 显示字符串
      //         //       ips.show_string( 0 , 16*4, "prospect");
      //         //       // ips.show_string( 0 , 16*5, "r_border_");
      //         //       // ips.show_string( 0 , 16*6, "l_border_");
      //         //       ips.show_string( 0 , 16*5, "r_border_begin");
      //         //       ips.show_string( 0 , 16*6, "l_border_begin");
      //         //       ips.show_string( 0 , 16*7, "l_border_lostnum");
      //         //       ips.show_string( 0 , 16*8, "r_border_lostnum");
      //         //       ips.show_string( 0 , 16*9, "error0");
      //         //       ips.show_string( 0 , 16*10, "total_pulse");
      //         //       ips.show_string( 0 , 16*11, "l_continuous");
      //         //       ips.show_string( 0 , 16*12, "dl1x_distance_raw");
      //         //       ips.show_string( 0 , 16*13, "lost_count");
      //         //
      //         //
      //         //       // 显示字符串
      //         //       ips.show_int(150, 16 * 2, elementDetector.LeftCirque_Flag + elementDetector.RightCirque_Flag +elementDetector.Cross_Flag, 4);      //占4位
      //         //       ips.show_int(150, 16 * 3,lineTracker.line_detect_center , 4);      //占4位
      //         //       ips.show_int(150, 16 * 4,centerLine.get_prospect() , 4);      //占4位
      //         //       // ips.show_int(150, 16 * 5,lineTracker.r_border_[centerLine.get_prospect()] , 4);      //占4位
      //         //       // ips.show_int(150, 16 * 6,lineTracker.l_border_[centerLine.get_prospect()] , 4);      //占4位
      //         //       ips.show_int(150, 16 * 5,lineTracker.r_border_begin , 4);      //占4位
      //         //       ips.show_int(150, 16 * 6,lineTracker.l_border_begin , 4);      //占4位
      //         //       ips.show_int(150, 16 * 7,lineTracker.l_border_lostnum , 4);      //占4位
      //         //       ips.show_int(150, 16 * 8,lineTracker.r_border_lostnum , 4);      //占4位
      //         //       ips.show_float(150, 16 * 9,centerLine.getError() , 2,6);      //占4位
      //         //       ips.show_float(150, 16 * 10,odometer.total_pulse , 1,6);      //占4位
      //         //       ips.show_int(150, 16 * 11,lineTracker.l_border_continuous,3);      //占4位
      //         //       // if (elementDetector.Straight_Flag)
      //         //       // {ips.show_int(150, 16 * 12,1,3);}      //占4位
      //         //       // else
      //         //       // {ips.show_int(150, 16 * 12,0,3);}
      //         //       // if (elementDetector.R_Obstacle_flag || elementDetector.L_Obstacle_flag)
      //         //       //     {ips.show_int(150, 16 * 12,1,3);}      //占4位
      //         //       //         else
      //         //       //     {ips.show_int(150, 16 * 12,0,3);}
      //         //
      //         //       // ips.show_int(150, 16 * 12,lineTracker.r_border_continuous,3);      //占4位
      //         //       ips.show_int(150, 16 * 12,dl1x_distance_raw,4);      //占4位
      //         //       ips.show_int(150, 16 * 13,lineTracker.lost_count,4);      //占4位
      //         //
      //         //       // 只刷新一次屏幕（移到循环外面）
      //         //       ips.show_rgb565_image(20, 220, (const uint16 *)image_copy[0],
      //         //                             RESULT_COLS, RESULT_ROWS,
      //         //                             RESULT_COLS, RESULT_ROWS, 0);
      //         //       //duty_left_press = 500;
      //         //       //duty_right_press = 500;
      //         //       esc_pwm.set_duty(500);
      //         //   }
      //         //
      //         // //  endregion
      //
      //       }
      //   }

      //
      //
      //
      // endregion

                // region ==== 图像处理：阻塞读取 ====
        // 【阻塞读取】主循环在这里阻塞等待新帧，处理完再往下走
        auto t_read = std::chrono::high_resolution_clock::now();
        if (Mode == 2 && runFlag && cap.isOpened() && !program_exiting)
        {
            // ---------- 1. 阻塞读取 ----------
            if (!cap.read(frame)) {   // 阻塞直到有新帧（内部 = grab + retrieve）
                continue;
            }
            if (frame.empty()) continue;
            auto t_read_done = std::chrono::high_resolution_clock::now();

            // ---------- 2. 缩放 ----------
            cv::Mat img_120;
            cv::resize(frame, img_120, cv::Size(USED_COL, USED_ROW), 0, 0, cv::INTER_LINEAR);
            auto t_resize = std::chrono::high_resolution_clock::now();

            // ---------- 3. 转灰度 ----------
            if (img_120.channels() == 3)
                cvtColor(img_120, gray, COLOR_BGR2GRAY);
            else
                gray = img_120;
            auto t_gray = std::chrono::high_resolution_clock::now();

            // ---------- 4. 视觉算法 ----------
            runVisionPipeline(gray, preprocess, lineTracker, elementDetector, centerLine, yolo);
            auto t_vision = std::chrono::high_resolution_clock::now();

            // ---------- 5. 中线计算 + 圆环限幅 ----------
            error0 = centerLine.getError();
            bool in_cirque_state4 = (elementDetector.LeftCirque_Flag == 4 ||
                                     elementDetector.RightCirque_Flag == 4||
                                     elementDetector.LeftCirque_Flag == 6 ||
                                     elementDetector.RightCirque_Flag == 6);
            if (error0 > 16 && in_cirque_state4) {
                error0 = 16;
            } else if (error0 < -16 && in_cirque_state4) {
                error0 = -16;
            }
            auto t_error = std::chrono::high_resolution_clock::now();

            // ---------- 6. 方向环 ----------
            corr_position = pid_position->compute(static_cast<float>(error0));

            pid_position->Kp = (
                elementDetector.RightCirque_Flag == 4
                                || elementDetector.RightCirque_Flag == 5
                                || elementDetector.LeftCirque_Flag == 4
                                || elementDetector.LeftCirque_Flag == 5
                   )
                  ? (p_position + Cirque_Flag_kp)
                  : p_position;

            pid_position->Kp = (elementDetector.Cross_Flag >= 1)
              ? (p_position + Cross_Flag_Kp)
              : p_position;
            auto t_dir = std::chrono::high_resolution_clock::now();

            // ---------- 7. 状态变化检测 + 蜂鸣器 + 保存图片 ----------
            int cross_flag = elementDetector.Cross_Flag;
            int left_cirque_flag = elementDetector.LeftCirque_Flag;
            int right_cirque_flag = elementDetector.RightCirque_Flag;
            int l_obstacle_flag = elementDetector.R_Obstacle_flag;
            int r_obstacle_flag = elementDetector.L_Obstacle_flag;
            int slope_flag = elementDetector.Slope_flag;

            bool state_changed = (cross_flag != last_cross_flag) ||
                                 (left_cirque_flag != last_left_cirque_flag)||
                                 (right_cirque_flag != last_right_cirque_flag) ||
                                 (l_obstacle_flag != last_l_obstacle_flag ) ||
                                 (r_obstacle_flag != last_r_obstacle_flag ) ||
                                     (slope_flag != last_slope_flag );

            if (state_changed )
            {
                beep_countdown = 20;
                if (elementDetector.LeftCirque_Flag == 2  || elementDetector.RightCirque_Flag == 2)
                    cv::imwrite("/home/root/original_cap.jpg", preprocess.getIPMImage());
                if ( elementDetector.LeftCirque_Flag == 4 || elementDetector.RightCirque_Flag == 4)
                    cv::imwrite("/home/root/original_cap4.jpg", preprocess.getIPMImage());
                if (elementDetector.LeftCirque_Flag == 5 || elementDetector.RightCirque_Flag == 5)
                    cv::imwrite("/home/root/original_cap5.jpg", preprocess.getIPMImage());
                if (elementDetector.LeftCirque_Flag == 6 || elementDetector.RightCirque_Flag == 6)
                    cv::imwrite("/home/root/original_cap6.jpg", preprocess.getIPMImage());
                if (elementDetector.Cross_Flag == 4)
                    cv::imwrite("/home/root/original_capc.jpg", preprocess.getIPMImage());
                if (elementDetector.Cross_Flag == 1)
                    cv::imwrite("/home/root/original_capc1.jpg", preprocess.getIPMImage());
                if (elementDetector.Cross_Flag == 5)
                    cv::imwrite("/home/root/original_capc5.jpg", preprocess.getIPMImage());
                if (elementDetector.Slope_flag)
                    cv::imwrite("/home/root/original_caps.jpg", preprocess.getIPMImage());
                if (elementDetector.R_Obstacle_flag || elementDetector.L_Obstacle_flag)
                    cv::imwrite("/home/root/original_capo.jpg", preprocess.getIPMImage());
            }

            if (beep_countdown > 0) {
                beep.set_level(1);
                beep_countdown--;
            } else {
                beep.set_level(0);
            }

            last_cross_flag = cross_flag;
            last_left_cirque_flag = left_cirque_flag;
            last_right_cirque_flag = right_cirque_flag;
            last_r_obstacle_flag = r_obstacle_flag;
            last_l_obstacle_flag = l_obstacle_flag;
            last_slope_flag = slope_flag;
            auto t_state = std::chrono::high_resolution_clock::now();

            // ---------- 8. 打印各段耗时 ----------
            // static int tick = 0;
            // tick++;

            auto us = [](auto a, auto b)->long {
                return std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
            };
            // if (tick % 10 == 0)
            // {
            //     printf("[耗时] read=%5ld | resize=%4ld | gray=%4ld | vision=%5ld | error=%4ld | dir=%4ld | state=%4ld | total=%5ld us\n",
            //         us(t_read, t_read_done),
            //         us(t_read_done, t_resize),
            //         us(t_resize, t_gray),
            //         us(t_gray, t_vision),
            //         us(t_vision, t_error),
            //         us(t_error, t_dir),
            //         us(t_dir, t_state),
            //         us(t_read, t_state));
            // }
                     // IPS没有注释会导致车摆
      //   // region ===== IPS 显示逆透视图像（带边线信息）=====
      //
      //   cv::Mat ipm_img_raw = preprocess.getIPMImage();
      //   cv::Mat ipm_display;
      //   cv::flip(ipm_img_raw, ipm_display, -1);
      //
      //   if (!ipm_display.empty() && ipm_display.isContinuous())
      //   {
      //       const uint8_t* l_ipm = lineTracker.l_border_;
      //       const uint8_t* r_ipm = lineTracker.r_border_;
      //
      //       // 前瞻点做 180° 镜像
      //       int aim_x_flipped = RESULT_COLS - 1 - centerLine.points_test_X;
      //       int aim_y_flipped = RESULT_ROWS - 1 - centerLine.points_test_Y;
      //
      //       // 构造 RGB565 图像到 image_copy 缓冲区（单层循环）
      //       for (int y = 0; y < RESULT_ROWS; ++y)
      //       {
      //           const uint8_t* src_row = ipm_display.ptr<uint8_t>(y);
      //           uint16_t* dst_row = image_copy[y];
      //
      //           // 翻转后第 y 行 对应 原始边线第 (RESULT_ROWS-1-y) 行
      //           int src_y = RESULT_ROWS - 1 - y;
      //           uint8_t lx_orig = l_ipm[src_y];
      //           uint8_t rx_orig = r_ipm[src_y];
      //
      //           // 边线 x 坐标也做水平镜像（255 保持无效）
      //           uint8_t lx = (lx_orig != 255) ? (RESULT_COLS - 1 - lx_orig) : 255;
      //           uint8_t rx = (rx_orig != 255) ? (RESULT_COLS - 1 - rx_orig) : 255;
      //
      //           for (int x = 0; x < RESULT_COLS; ++x)
      //           {
      //               uint16_t rgb565;
      //
      //               // ---------- 优先级1：前瞻点（蓝色 5×5）----------
      //               if (abs(x - aim_x_flipped) <= 2 && abs(y - aim_y_flipped) <= 2)
      //               {
      //                   rgb565 = 0x001F;          // 蓝色
      //               }
      //               // ---------- 优先级2：左边界（红色，线宽 3）----------
      //               else if (lx != 255 && abs(x - lx) <= 1)
      //               {
      //                   rgb565 = 0xF800;          // 红色
      //               }
      //               // ---------- 优先级3：右边界（绿色，线宽 3）----------
      //               else if (rx != 255 && abs(x - rx) <= 1)
      //               {
      //                   rgb565 = 0x07E0;          // 绿色
      //               }
      //               // ---------- 优先级4：背景（灰度转 RGB565）----------
      //               else
      //               {
      //                   uint8_t g = src_row[x];
      //                   rgb565 = ((g >> 3) << 11) | ((g >> 2) << 5) | (g >> 3);
      //               }
      //
      //               // 字节序交换（IPS 通常需要大端 RGB565）
      //               dst_row[x] = ((rgb565 & 0xFF) << 8) | ((rgb565 & 0xFF00) >> 8);
      //           }
      //       }
      //
      //       ips.show_string( 0 , 16*2, "LeftCirque_Flag");                            // 显示字符串
      //       ips.show_string( 0 , 16*3, "line_detect_center");                            // 显示字符串
      //       ips.show_string( 0 , 16*4, "prospect");
      //       // ips.show_string( 0 , 16*5, "r_border_");
      //       // ips.show_string( 0 , 16*6, "l_border_");
      //       ips.show_string( 0 , 16*5, "r_border_begin");
      //       ips.show_string( 0 , 16*6, "l_border_begin");
      //       ips.show_string( 0 , 16*7, "l_border_lostnum");
      //       ips.show_string( 0 , 16*8, "r_border_lostnum");
      //       ips.show_string( 0 , 16*9, "error0");
      //       ips.show_string( 0 , 16*10, "total_pulse");
      //       ips.show_string( 0 , 16*11, "l_continuous");
      //       ips.show_string( 0 , 16*12, "dl1x_distance_raw");
      //       ips.show_string( 0 , 16*13, "lost_count");
      //
      //
      //       // 显示字符串
      //       ips.show_int(150, 16 * 2, elementDetector.LeftCirque_Flag + elementDetector.RightCirque_Flag +elementDetector.Cross_Flag, 4);      //占4位
      //       ips.show_int(150, 16 * 3,lineTracker.line_detect_center , 4);      //占4位
      //       ips.show_int(150, 16 * 4,centerLine.get_prospect() , 4);      //占4位
      //       // ips.show_int(150, 16 * 5,lineTracker.r_border_[centerLine.get_prospect()] , 4);      //占4位
      //       // ips.show_int(150, 16 * 6,lineTracker.l_border_[centerLine.get_prospect()] , 4);      //占4位
      //       ips.show_int(150, 16 * 5,lineTracker.r_border_begin , 4);      //占4位
      //       ips.show_int(150, 16 * 6,lineTracker.l_border_begin , 4);      //占4位
      //       ips.show_int(150, 16 * 7,lineTracker.l_border_lostnum , 4);      //占4位
      //       ips.show_int(150, 16 * 8,lineTracker.r_border_lostnum , 4);      //占4位
      //       ips.show_float(150, 16 * 9,centerLine.getError() , 2,6);      //占4位
      //       ips.show_float(150, 16 * 10,odometer.total_pulse , 1,6);      //占4位
      //       ips.show_int(150, 16 * 11,lineTracker.l_border_continuous,3);      //占4位
      //       // if (elementDetector.Straight_Flag)
      //       // {ips.show_int(150, 16 * 12,1,3);}      //占4位
      //       // else
      //       // {ips.show_int(150, 16 * 12,0,3);}
      //       // if (elementDetector.R_Obstacle_flag || elementDetector.L_Obstacle_flag)
      //       //     {ips.show_int(150, 16 * 12,1,3);}      //占4位
      //       //         else
      //       //     {ips.show_int(150, 16 * 12,0,3);}
      //
      //       // ips.show_int(150, 16 * 12,lineTracker.r_border_continuous,3);      //占4位
      //       ips.show_int(150, 16 * 12,dl1x_distance_raw,4);      //占4位
      //       ips.show_int(150, 16 * 13,lineTracker.lost_count,4);      //占4位
      //
      //       // 只刷新一次屏幕（移到循环外面）
      //       ips.show_rgb565_image(20, 220, (const uint16 *)image_copy[0],
      //                             RESULT_COLS, RESULT_ROWS,
      //                             RESULT_COLS, RESULT_ROWS, 0);
      //       //duty_left_press = 500;
      //       //duty_right_press = 500;
      //       esc_pwm.set_duty(500);
      //   }
      //
      // //  endregion
        }
        // endregion

            //两种模式 1->调参 2->运行 Mode由拨码开关2控制(逐飞派)
            switch (Mode)
            {
                // region ==== 1->调参 ====
                case 1:
                {
                    uint8_t keyValue = key_scan();
                    if ((keyValue ^ keyOld) & keyValue) //以按键下降沿来检测
                    {
                        Menu->handleInput(keyValue); //捕获按键和编码器信号来控制菜单
                        Menu->updateDisplay(); //具体菜单架构在menu.cpp中实现
                    }
                    keyOld = keyValue;

                    system_delay_ms(20);
                }
                    break;

                // endregion

                // region ==== 2->运行 ====
                case 2:
                    if (runFlag == true)
                    {
                        // cap.grab(); //在主循环中持续进行非阻塞地捕获

                        if (odometer.total_pulse > 3) // 总的里程计要大于3,才会识别减速
                        {
                            if (zebra_meter == 0)
                            {
                                if (elementDetector.Zebra_crossing_flag) //斑马线停车
                                {
                                    zebra_meter = odometer.total_pulse;
                                }
                            }
                            else
                            {
                                if (zebra_meter + 0.5 < odometer.total_pulse)
                                {
                                    printf("检测到斑马线，触发退出\n");
                                    program_exiting = true; //退出标志位
                                    runFlag = false;
                                    cleanup();
                                    zebra_meter = 0;
                                }
                            }
                        }
                        //region ==== 出赛道保护停车 ====

                        // 对应配置光电管引脚
                        // if (gray_meter == 0)
                        // {
                        //     if (gray_in.readValue()) //出赛道保护停车
                        //     {
                        //         gray_meter = processor.total_pulse;
                        //     }
                        // }
                        // else
                        // {
                        //     if (gray_in.readValue())
                        //     {
                        //         if ((gray_meter + 0.7) < processor.total_pulse)
                        //         {
                        //             printf("出赛道保护");
                        //             gray_meter = 0;
                        //             program_exiting = true; //退出标志位
                        //runFlag//             runFlag = false;
                        //             cleanup();
                        //         }
                        //     }
                        //     else
                        //     {
                        //         if ((gray_meter + 0.3) < processor.total_pulse)
                        //         { if (runFlag == true)
                        //             gray_meter = 0;
                        //         }
                        //     }
                        // }

                        // endregion
                        // ===== 按键右键触发：运行中紧急停车 =====
                        uint8_t keyValue = key_scan();
                        if ((keyValue ^ keyOld) & keyValue) // 下降沿检测
                        {
                            if (keyValue == KEY_LEFT)
                            {
                                printf("按键右键触发紧急停车\n");
                                program_exiting = true;
                                runFlag = false;
                                cleanup();
                            }
                        }
                        keyOld = keyValue;
                        // // ===== 新增：已发车时避免主循环空转 =====
                        // if (!g_image_ready)
                        // {
                        //     system_delay_ms(1);
                        // }
                    }
                    else
                    {
                        uint8_t keyValue = key_scan();
                        if ((keyValue ^ keyOld) & keyValue) //以按键下降沿来检测
                        {
                            if (keyValue == KEY_RIGHT)
                            {
                                cap.open(CAM_PATH);
                                if (!cap.isOpened())
                                {
                                    std::cerr << "摄像头初始化失败！" << std::endl;
                                    return -1;
                                }

                                cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M','J','P','G'));
                                cap.set(cv::CAP_PROP_FRAME_WIDTH,  CAM_WIDTH);
                                cap.set(cv::CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT);
                                cap.set(cv::CAP_PROP_FPS,          CAM_FPS);

                                // 手动曝光，值 100（范围 0~2500，按需改）
                                cap.set(cv::CAP_PROP_AUTO_EXPOSURE, CAM_AUTO_EXPOSURE_DISABLE);
                                cap.set(cv::CAP_PROP_EXPOSURE,      400);

                                printf("cam opened: %dx%d @ %.0f fps, exposure=%.0f\n",
                                       (int)cap.get(cv::CAP_PROP_FRAME_WIDTH),
                                       (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT),
                                       cap.get(cv::CAP_PROP_FPS),
                                       cap.get(cv::CAP_PROP_EXPOSURE));

                                system_delay_ms(500);
                                uint16_t delayMs = ((duty_left_press + duty_right_press) / 2 - 500.0f) > 0
                                                       ? static_cast<uint16_t>((duty_left_press + duty_right_press) / 2 -
                                                           500.0f) + 500U
                                                       : 1U;

                                printf("已发车!\n");
                                runFlag = true;
                                esc_pwm.set_duty(static_cast<uint16_t>(duty_right_press));
                                system_delay_ms(delayMs); //延时使负压先稳定开启 避免开始时使车身不稳
                                // cap.grab();
                                program_exiting = false;
                                // lq_ncnn_preload();
                            }
                        }
                        keyOld = keyValue;
                        system_delay_ms(10);
                    }
                    break;

                // endregion
            }

    }

    return 0;
}