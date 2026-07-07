// ============================================
// 智能车视觉自主导航主控程序
// 平台：龙芯2K0300 (LoongArch) + Buildroot
// ============================================

// ---------- 视觉处理模块 ----------
#include "VisionPipeline.h"
#include "ImgPreprocess.h"
#include "ImgLineTracker.h"
#include "ImgElementDetector.h"
#include "ImgOdometer.h"
#include "ImgCenterLine.h"
#include "ImgYolo.h"

// ---------- 控制与算法 ----------
#include "pid_.h"
#include "imu.h"
#include "key.hpp"
#include "Menu.h"
#include "GPIO.h"
#include "params.h"

// ---------- 龙芯逐飞库 ----------
#include "zf_device_imu.hpp"
#include "zf_driver_encoder.hpp"
#include "zf_driver_gpio.hpp"
#include "zf_driver_pwm.hpp"
#include "zf_driver_delay.hpp"
#include "zf_device_ips200_fb.hpp"
#include "zf_driver_pit.hpp"
#include "zf_device_dl1x.hpp"

// ---------- 标准库 ----------
#include <fstream>
#include <regex>
#include <math.h>

// ============================================
// region 宏定义
// ============================================
#define CAM_WIDTH     160
#define CAM_HEIGHT    120
#define CAM_FPS       180
#define CAM_PATH      "/dev/video0"
#define CAM_AUTO_EXPOSURE_DISABLE 1
#define CAM_DEFAULT_EXPOSURE      300

#define SWITCH_1     ZF_GPIO_KEY_1
#define BEEP_PATH    ZF_GPIO_BEEP
#define ENCODER_QUAD_1_PATH  ZF_ENCODER_QUAD_1
#define ENCODER_QUAD_2_PATH  ZF_ENCODER_QUAD_2
#define PWM_1_PATH   ZF_PWM_MOTOR_1
#define DIR_1_PATH   ZF_GPIO_MOTOR_1
#define PWM_2_PATH   ZF_PWM_MOTOR_2
#define DIR_2_PATH   ZF_GPIO_MOTOR_2
#define ESC_PATH     ZF_PWM_ESC_1
#define MAX_DUTY     (9500)
#define BATTERY_DIV_RATIO  (11)

// ============================================
// region 全局变量（单一定义点）
// ============================================
using namespace std;
using namespace cv;

// ----- 图像与摄像头 -----
cv::VideoCapture cap;
Mat img_lhc, frame, gray, img_new;
volatile double error0;

// ----- 电机控制 -----
int16 duty_left, duty_right;
float overspeed;
float duty_left_press, duty_right_press;
float v_left, v_right;
float encoder_left[5] = {0};
float encoder_right[5] = {0};
float v_target, v_target_left, v_target_right;
int16 corr_l, corr_r;
volatile float corr_position;
float corr_gyroz;

// ----- 程序状态 -----
volatile bool runFlag = false;
volatile bool runFlagOld = false;
volatile bool program_exiting = true;
uint8_t Key, Mode = 1, Mode_Old = 0, last_switch0;

// ----- 编码器菜单导航 -----
double pulse, last_total_pulse;
const double encoder_step_threshold = 20.0f;

// ----- PID参数（从input.txt加载） -----
float p_l, i_l, d_l, p_r, i_r, d_r;
float p_position, d_position, p_gyroz, d_gyroz;

// ----- 电源监测（预留） -----
uint16 adc_reg = 0;
float adc_scale = 0;
uint16 battery_vol = 0;
uint16_t v_flag;

// ----- 里程计与IMU -----
constexpr float k = 0.0006;
constexpr float imu_k = 50;
int16 imu_gyro_z;
double zebra_meter = 0, gray_meter = 0;

// ----- PID对象指针 -----
IncrementalPID* pid_left_ctrl = nullptr;
IncrementalPID* pid_right_ctrl = nullptr;
PositionPID*    pid_position = nullptr;
GyrozPID*       pid_gyroz = nullptr;

// ----- 图像回调标志（预留多线程） -----
volatile bool g_image_ready = false;
volatile bool g_program_exit = false;

// ----- 元素状态记忆（用于边沿检测与蜂鸣器） -----
static int last_cross_flag = 0;
static int last_left_cirque_flag = 0;
static int last_right_cirque_flag = 0;
static int last_l_obstacle_flag = 0;
static int last_r_obstacle_flag = 0;
static int last_slope_flag = 0;
static int beep_countdown = 0;

// ----- 绕行策略 -----
uint8_t strategy_state = 0;
int turn_dir = 0;
enum dl1x_device_type_enum dl1x_dev_type = NO_FIND_DEVICE;

// ----- PWM设备信息 -----
struct pwm_info drv8701e_pwm_1_info;
struct pwm_info drv8701e_pwm_2_info;
struct pwm_info esc_info;

// ----- 图像拷贝缓冲区（TCP图传预留） -----
uint16 image_copy[RESULT_ROWS][RESULT_COLS];

// ============================================
// region 外部声明（其他翻译单元已定义）
// ============================================
// key.cpp 中已定义，此处仅声明，避免多重定义链接错误
extern uint8_t keyOld;

// ============================================
// region 视觉/硬件对象实例化
// ============================================
ImgPreprocess preprocess;
ImgLineTracker lineTracker;
ImgOdometer odometer;
ImgElementDetector elementDetector(lineTracker, odometer);
ImgCenterLine centerLine(lineTracker, elementDetector);
ImgYolo yolo(lineTracker, elementDetector, odometer, centerLine);

zf_device_dl1x dl1x_dev;
zf_driver_gpio ncnn_1("/dev/zf_gpio_ncnn_1", O_RDONLY);
zf_driver_gpio ncnn_2("/dev/zf_gpio_ncnn_2", O_RDONLY);
zf_driver_gpio ncnn_3("/dev/zf_gpio_ncnn_3", O_RDONLY);
zf_driver_encoder encoder_quad_1(ENCODER_QUAD_1_PATH);
zf_driver_encoder encoder_quad_2(ENCODER_QUAD_2_PATH);
zf_driver_gpio  beep(BEEP_PATH, O_RDWR);
zf_driver_gpio  gpio_switch(SWITCH_1, O_RDWR);
zf_device_imu   imu_dev;
zf_driver_gpio  drv8701e_dir_1(DIR_1_PATH, O_RDWR);
zf_driver_gpio  drv8701e_dir_2(DIR_2_PATH, O_RDWR);
zf_driver_pwm   drv8701e_pwm_1(PWM_1_PATH);
zf_driver_pwm   drv8701e_pwm_2(PWM_2_PATH);
zf_driver_pwm   esc_pwm(ESC_PATH);
zf_device_ips200 ips;
zf_driver_pit   pit_control;

auto Menu = new menuNavigator(ips);

// ============================================
// region 工具函数
// ============================================

/** 读取NCNN硬件状态（3位GPIO组合） */
inline uint8_t read_ncnn_state()
{
    uint8_t b0 = ncnn_1.get_level();
    uint8_t b1 = ncnn_2.get_level();
    uint8_t b2 = ncnn_3.get_level();
    return (b2 << 2) | (b1 << 1) | b0;
}

/** 编码器读取与里程计更新
 *  左轮直接读取，右轮取反（安装方向相反）
 *  系数1.25：脉冲数→速度量纲转换
 *  里程计：平均速度 × 时间 × 脉冲-米系数k
 */
void encoder_get()
{
    v_left  = static_cast<float>(encoder_quad_1.get_count()) * 1.25f;
    v_right = static_cast<float>(-encoder_quad_2.get_count()) * 1.25f;
    encoder_quad_1.clear_count();
    encoder_quad_2.clear_count();
    odometer.total_pulse += ((fabs(v_left) + fabs(v_right)) * 0.5f * 0.05f * k);
}

/** 模板限幅函数 */
template <typename T>
constexpr const T& clamp(const T& v, const T& lo, const T& hi)
{
    return (v < lo) ? lo : (v > hi) ? hi : v;
}

/** 左轮电机输出（DIR物理反接软件修正）
 *  由于左轮驱动板DIR线物理接反，set_level电平与右轮相反：
 *  duty>=0 时 set_level(0) 为正转，duty<0 时 set_level(1) 为反转
 */
inline void motor_left_output(int16_t duty)
{
    if (duty >= 0) {
        drv8701e_dir_2.set_level(0);   // 反接修正：0=正转
        drv8701e_pwm_2.set_duty(duty);
    } else {
        drv8701e_dir_2.set_level(1);   // 反接修正：1=反转
        drv8701e_pwm_2.set_duty(-duty);
    }
}

/** 右轮电机输出（接线正常） */
inline void motor_right_output(int16_t duty)
{
    if (duty >= 0) {
        drv8701e_dir_1.set_level(1);
        drv8701e_pwm_1.set_duty(duty);
    } else {
        drv8701e_dir_1.set_level(0);
        drv8701e_pwm_1.set_duty(-duty);
    }
}

// ============================================
// region PIT定时器回调（3ms周期，控制核心）
// ============================================

/**
 * @brief PIT周期性回调（每3ms执行一次）
 * @detail 双模式架构：
 *         - Mode=1：菜单调参，编码器作为菜单输入，不控制电机
 *         - Mode=2：自动循迹，三串级PID（方向环→角速度环→速度环）
 */
void pit_callback()
{
    static uint32_t tick = 0;
    tick++;

    // ========================================
    // Mode 1：菜单调参模式
    // ========================================
    if (Mode == 1)
    {
        // 读取右编码器作为菜单滚轮（右轮抬起离地，仅作输入）
        v_right = -encoder_quad_2.get_count();
        pulse += v_right * 0.05f;

        if (pulse - last_total_pulse > encoder_step_threshold)
        {
            encoderUpdateUPFlag = true;    // 菜单向上（全局标志，Menu类使用）
            last_total_pulse = pulse;
        }
        else if (-(pulse - last_total_pulse) > encoder_step_threshold)
        {
            encoderUpdateDownFlag = true;  // 菜单向下
            last_total_pulse = pulse;
        }
        return;  // 调参模式不执行电机控制
    }

    // ========================================
    // Mode 2：自动循迹/视觉导航模式
    // ========================================
    if (program_exiting) return;

    // ----------------------------------------
    // 第一层：角速度环（方向环输出作为目标）
    // ----------------------------------------
    imu_gyro_z = imu_dev.get_gyro_z();

    // 动态调整角速度环Kp：大偏差（弯道/急弯）时增强响应
    pid_gyroz->Kp = (std::abs(error0) >= 15.0f) ? (p_gyroz + 0.06f) : p_gyroz;

    // 角速度环计算：目标角速度 = -corr_position（方向环输出取反，负反馈）
    // 输出corr_gyroz用于差速控制，修正车身偏转
    corr_gyroz = pid_gyroz->compute(imu_gyro_z, -corr_position);

    // ----------------------------------------
    // 第二层：速度环（编码器反馈）
    // ----------------------------------------
    encoder_get();

    // 读取NCNN神经网络状态（预留，用于元素分类）
    uint8_t ncnn_code = read_ncnn_state();
    static uint8_t last_ncnn_code = 0xFF;
    if (ncnn_code != last_ncnn_code) {
        last_ncnn_code = ncnn_code;
    }

    // ----------------------------------------
    // 绕行/避障状态保存与恢复机制
    // 目的：绕行期间屏蔽十字/圆环检测，避免误判；结束后恢复
    // ----------------------------------------
    static struct {
        int cross_flag;
        int left_cirque;
        int right_cirque;
        float v_target;
        bool saved;
    } pre_turn = {0, 0, 0, 530.0f, false};
    static uint8_t last_strategy = 0;

    // 上升沿：刚进入绕行 → 保存当前状态并清零元素标志
    if (strategy_state == 1 && last_strategy == 0)
    {
        pre_turn.cross_flag = elementDetector.Cross_Flag;
        pre_turn.left_cirque  = elementDetector.LeftCirque_Flag;
        pre_turn.right_cirque = elementDetector.RightCirque_Flag;
        pre_turn.v_target     = v_target;
        pre_turn.saved        = true;

        // 绕行期间屏蔽元素检测，避免干扰
        elementDetector.RightCirque_Flag = 0;
        elementDetector.LeftCirque_Flag  = 0;
        elementDetector.Cross_Flag = 0;
    }
    // 下降沿：绕行结束 → 恢复之前保存的状态
    else if (strategy_state == 0 && last_strategy == 1 && pre_turn.saved)
    {
        elementDetector.Cross_Flag = pre_turn.cross_flag;
        elementDetector.LeftCirque_Flag  = pre_turn.left_cirque;
        elementDetector.RightCirque_Flag = pre_turn.right_cirque;
        v_target = pre_turn.v_target;
        pre_turn.saved = false;
    }
    last_strategy = strategy_state;

    // ----------------------------------------
    // 第三层：速度环PID计算与电机输出
    // ----------------------------------------
    if (pid_left_ctrl && pid_right_ctrl)
    {
        // 根据赛道状态计算左右轮目标速度
        // 直道/弯道均应用角速度环差速修正，基础速度v_target由元素检测动态调整
        if (elementDetector.Straight_Flag)
        {
            v_target_left  = v_target - corr_gyroz;
            v_target_right = v_target + corr_gyroz;
        }
        else
        {
            v_target_left  = v_target - corr_gyroz;
            v_target_right = v_target + corr_gyroz;
        }

        // 增量式PID：输出为占空比修正量
        corr_l = pid_left_ctrl->compute(v_target_left, v_left);
        corr_r = pid_right_ctrl->compute(v_target_right, v_right);

        // 累加修正量到当前占空比，并限幅
        duty_left  = ::clamp(duty_left + corr_l, -MAX_DUTY, MAX_DUTY);
        duty_right = ::clamp(duty_right + corr_r, -MAX_DUTY, MAX_DUTY);

        // 调试打印：每120个周期（约360ms）输出一次
        static int tick_pid = 0;
        tick_pid++;
        if (tick_pid % 120 == 0)
        {
            printf("error0=%.2f imu=%d vt_l=%.1f vt_r=%.1f | corr_l=%d corr_r=%d duty_l=%d duty_r=%d\n",
                   error0, imu_gyro_z, v_target_left, v_target_right,
                   corr_l, corr_r, duty_left, duty_right);
        }

        // 输出到电机驱动器（含方向控制）
        motor_right_output(duty_right);
        motor_left_output(duty_left);
    }

    // TOF测距（预留，用于坡道/障碍物辅助判断）
    if (NO_FIND_DEVICE != dl1x_dev_type)
        dl1x_distance_raw = dl1x_dev.get_distance();
}

// ============================================
// region 清理与信号处理
// ============================================

/**
 * @brief 程序退出清理函数
 * @detail 1. 保存参数到input.txt
 *         2. 闭环减速停车（柔和停车，防止急停冲击）
 *         3. 关闭所有硬件输出
 */
void cleanup()
{
    printf("odometer=%.3f Cross=%d RC=%d LC=%d\n",
           odometer.total_pulse, elementDetector.Cross_Flag,
           elementDetector.RightCirque_Flag, elementDetector.LeftCirque_Flag);
    printf("程序退出，执行清理\n");

    // 保存菜单修改后的参数
    if (!saveParams("input.txt"))
        cout << "保存参数失败！" << endl;

    // ---------- 闭环减速停车 ----------
    // 目标速度设为0，让PID自然把速度降到0，避免急停导致车身前冲或齿轮损伤
    int max_attempts = 100;  // 最多500ms（100×5ms）
    v_target_left = v_target_right = 0;

    for (int i = 0; i < max_attempts; ++i)
    {
        encoder_get();  // 读取当前速度
        if (pid_left_ctrl && pid_right_ctrl)
        {
            // 速度环计算减速过程
            corr_l = pid_left_ctrl->compute(v_target_left, v_left);
            corr_r = pid_right_ctrl->compute(v_target_right, v_right);

            duty_left  = ::clamp(duty_left + corr_l, -MAX_DUTY, MAX_DUTY);
            duty_right = ::clamp(duty_right + corr_r, -MAX_DUTY, MAX_DUTY);

            motor_left_output(duty_left);
            motor_right_output(duty_right);
        }
        // 当两轮速度均小于2时，认为已停稳，提前退出
        if ((abs(v_left) < 2) && (abs(v_right) < 2))
        {
            printf("速度已接近为零，提前退出\n");
            break;
        }
        system_delay_ms(5);
    }

    // ---------- 硬件关闭 ----------
    drv8701e_pwm_1.set_duty(0);  // 右轮停
    drv8701e_pwm_2.set_duty(0);  // 左轮停
    esc_pwm.set_duty(0);         // 负压停
    beep.set_level(0);           // 蜂鸣器关闭

    // 释放摄像头
    cap.release();

    // 清零状态，便于下次运行
    odometer.total_pulse = 0;
    elementDetector.Cross_Flag = 0;
    elementDetector.LeftCirque_Flag = 0;
    elementDetector.RightCirque_Flag = 0;
    elementDetector.Straight_Flag = 0;

    pit_control.stop();  // 停止PIT定时器
}

/** SIGINT信号处理（Ctrl+C安全退出） */
void sigint_handler(int signum)
{
    program_exiting = true;
    printf("收到Ctrl+C\n");
    system_delay_ms(50);  // 给PIT线程时间响应退出标志
    cleanup();
    exit(0);
}

// ============================================
// region 主函数
// ============================================

int main(int, char**)
{
    // ----------------------------------------
    // 阶段1：硬件初始化
    // ----------------------------------------

    // 读取PWM设备信息（频率、极性等，由设备树配置）
    drv8701e_pwm_1.get_dev_info(&drv8701e_pwm_1_info);
    drv8701e_pwm_2.get_dev_info(&drv8701e_pwm_2_info);
    esc_pwm.get_dev_info(&esc_info);

    // 初始化IPS屏幕（帧缓冲设备）
    ips.init("/dev/fb0");

    // 初始化IMU（陀螺仪）
    imu_dev.init();

    // 初始化TOF测距
    dl1x_dev_type = dl1x_dev.init();
    if (NO_FIND_DEVICE == dl1x_dev_type)
        printf("[WARN] DL1X 未找到\r\n");
    else
        printf("DL1X 初始化成功\r\n");

    // 编码器初始清零（防止上次运行残留数据）
    encoder_quad_2.clear_count();

    // ----------------------------------------
    // 阶段2：参数加载与PID实例化
    // ----------------------------------------

    // 从input.txt读取PID参数、目标速度、负压占空比等
    if (!readParams("input.txt")) return 1;

    // 根据读取的参数创建PID控制器对象
    pid_left_ctrl  = new IncrementalPID(p_l, i_l, d_l);   // 左轮速度环
    pid_right_ctrl = new IncrementalPID(p_r, i_r, d_r);   // 右轮速度环
    pid_position   = new PositionPID(p_position, d_position); // 方向环
    pid_gyroz      = new GyrozPID(p_gyroz, d_gyroz);          // 角速度环

    // 显示菜单初始界面
    Menu->updateDisplay();

    // 注册Ctrl+C信号处理
    signal(SIGINT, sigint_handler);

    // 启动PIT定时器：3ms周期，回调pit_callback
    // 这是整个控制系统的"心跳"，所有实时控制在此中断中完成
    pit_control.init_ms(3, pit_callback);

    // ----------------------------------------
    // 阶段3：主循环（状态机）
    // ----------------------------------------
    while (1)
    {
        // 读取拨码开关状态：0=Mode1调参，1=Mode2运行
        Mode_Old = Mode;
        Mode = gpio_switch.get_level() ? 2 : 1;

        // 模式切换检测（边沿触发）
        if (Mode ^ Mode_Old)
        {
            if (Mode == 2)
                printf("切换到运行模式（视觉自主导航）\n");
            else
            {
                // 从运行切回调参：强制停车并置退出标志
                runFlag = false;
                program_exiting = true;
                printf("切换到调参模式\n");
            }
        }

        // ====================================
        // 状态机：根据Mode执行不同逻辑
        // ====================================
        switch (Mode)
        {
            // ========================================
            // Mode 1：菜单调参模式
            // ========================================
            case 1:
            {
                // 扫描板载按键（逐飞开发板独立按键）
                uint8_t keyValue = key_scan();

                // 下降沿检测：只在按键按下瞬间触发（避免长按重复）
                if ((keyValue ^ keyOld) & keyValue)
                {
                    Menu->handleInput(keyValue);  // 菜单处理按键/编码器
                    Menu->updateDisplay();        // 刷新IPS屏幕显示
                }
                keyOld = keyValue;  // 使用key.cpp中定义的全局keyOld

                system_delay_ms(20);  // 调参模式20ms轮询，无需高实时性
            }
            break;

            // ========================================
            // Mode 2：视觉自主导航模式
            // ========================================
            case 2:
            {
                // ---------- 子状态：已发车 ----------
                if (runFlag == true)
                {
                    // ----- 自动停车保护：斑马线检测 -----
                    // 原理：检测到斑马线后，继续行驶0.5米再停车（冲出斑马线）
                    if (odometer.total_pulse > 3)  // 起步3米内不检测（避免误判）
                    {
                        if (zebra_meter == 0)
                        {
                            // 首次检测到斑马线，记录当前里程
                            if (elementDetector.Zebra_crossing_flag)
                                zebra_meter = odometer.total_pulse;
                        }
                        else
                        {
                            // 已记录斑马线，行驶超过0.5米后触发停车
                            if (zebra_meter + 0.5 < odometer.total_pulse)
                            {
                                printf("检测到斑马线，触发退出\n");
                                program_exiting = true;
                                runFlag = false;
                                cleanup();
                                zebra_meter = 0;
                            }
                        }
                    }

                    // ----- 板载按键紧急停车（KEY_LEFT） -----
                    uint8_t keyValue = key_scan();
                    if ((keyValue ^ keyOld) & keyValue)
                    {
                        if (keyValue == KEY_LEFT)
                        {
                            printf("按键触发紧急停车\n");
                            program_exiting = true;
                            runFlag = false;
                            cleanup();
                        }
                    }
                    keyOld = keyValue;

                    // ----- 图像处理与视觉导航 -----
                    if (cap.isOpened() && !program_exiting)
                    {
                        // 1. 从摄像头读取一帧（阻塞式，等待硬件完成采集）
                        if (!cap.read(frame)) { continue; }
                        if (frame.empty()) continue;

                        // 2. 图像缩放：原始分辨率(160×120) → 处理分辨率(USED_COL×USED_ROW)
                        //    使用线性插值，平衡精度与速度
                        cv::Mat img_120;
                        cv::resize(frame, img_120, cv::Size(USED_COL, USED_ROW), 0, 0, cv::INTER_LINEAR);

                        // 3. 颜色空间转换：BGR → Gray（视觉算法基于灰度）
                        if (img_120.channels() == 3)
                            cvtColor(img_120, gray, COLOR_BGR2GRAY);
                        else
                            gray = img_120;

                        // 4. 运行视觉管线（核心算法）
                        //    流程：逆透视变换 → 边线搜索 → 元素识别 → 中线计算
                        runVisionPipeline(gray, preprocess, lineTracker, elementDetector, centerLine, yolo);

                        // 5. 获取导航偏差：中线相对于图像中心的水平偏移
                        //    error0 > 0：赛道右偏，需左转；error0 < 0：赛道左偏，需右转
                        error0 = centerLine.getError();

                        // 圆环状态4/6时限制error0幅值，防止出环时方向环过冲
                        bool in_cirque_state4 = (elementDetector.LeftCirque_Flag == 4 ||
                                                 elementDetector.RightCirque_Flag == 4 ||
                                                 elementDetector.LeftCirque_Flag == 6 ||
                                                 elementDetector.RightCirque_Flag == 6);
                        if (error0 > 16 && in_cirque_state4) error0 = 16;
                        else if (error0 < -16 && in_cirque_state4) error0 = -16;

                        // 6. 方向环计算（位置式PD）
                        //    输入：error0（像素偏差）；输出：corr_position（期望角速度）
                        corr_position = pid_position->compute(static_cast<float>(error0));

                        // 动态调整方向环Kp：圆环状态4/5时增强响应（出环需要快速回正）
                        pid_position->Kp = (
                            elementDetector.RightCirque_Flag == 4 ||
                            elementDetector.RightCirque_Flag == 5 ||
                            elementDetector.LeftCirque_Flag == 4 ||
                            elementDetector.LeftCirque_Flag == 5)
                            ? (p_position + Cirque_Flag_kp) : p_position;

                        // 十字状态增强：过十字时需要更灵敏的方向修正
                        pid_position->Kp = (elementDetector.Cross_Flag >= 1)
                            ? (p_position + Cross_Flag_Kp) : p_position;

                        // 7. 赛道元素状态变化检测 → 蜂鸣器提示 + 存图调试
                        int cross_flag = elementDetector.Cross_Flag;
                        int left_cirque_flag = elementDetector.LeftCirque_Flag;
                        int right_cirque_flag = elementDetector.RightCirque_Flag;
                        int l_obstacle_flag = elementDetector.R_Obstacle_flag;
                        int r_obstacle_flag = elementDetector.L_Obstacle_flag;
                        int slope_flag = elementDetector.Slope_flag;

                        // 任一元素状态变化即触发
                        bool state_changed = (cross_flag != last_cross_flag) ||
                                             (left_cirque_flag != last_left_cirque_flag) ||
                                             (right_cirque_flag != last_right_cirque_flag) ||
                                             (l_obstacle_flag != last_l_obstacle_flag) ||
                                             (r_obstacle_flag != last_r_obstacle_flag) ||
                                             (slope_flag != last_slope_flag);

                        if (state_changed)
                        {
                            beep_countdown = 20;  // 蜂鸣器响20个PIT周期（约60ms）

                            // 按不同状态保存调试图像到/home/root/，便于赛后分析
                            if (elementDetector.LeftCirque_Flag == 2 || elementDetector.RightCirque_Flag == 2)
                                cv::imwrite("/home/root/original_cap.jpg", preprocess.getIPMImage());
                            if (elementDetector.LeftCirque_Flag == 4 || elementDetector.RightCirque_Flag == 4)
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

                        // 蜂鸣器倒计时控制
                        if (beep_countdown > 0) {
                            beep.set_level(1);
                            beep_countdown--;
                        } else {
                            beep.set_level(0);
                        }

                        // 更新状态记忆，供下一周期比较
                        last_cross_flag = cross_flag;
                        last_left_cirque_flag = left_cirque_flag;
                        last_right_cirque_flag = right_cirque_flag;
                        last_r_obstacle_flag = r_obstacle_flag;
                        last_l_obstacle_flag = l_obstacle_flag;
                        last_slope_flag = slope_flag;
                    }

                    system_delay_ms(5);  // 主循环短暂延时，避免空转占满CPU
                }
                // ---------- 子状态：等待发车 ----------
                else
                {
                    // 扫描按键，等待KEY_RIGHT发车
                    uint8_t keyValue = key_scan();
                    if ((keyValue ^ keyOld) & keyValue)
                    {
                        if (keyValue == KEY_RIGHT)
                        {
                            // 1. 初始化摄像头（V4L2接口）
                            cap.open(CAM_PATH);
                            if (!cap.isOpened())
                            {
                                std::cerr << "摄像头初始化失败！" << std::endl;
                                return -1;
                            }

                            // 配置摄像头参数
                            cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M','J','P','G'));
                            cap.set(cv::CAP_PROP_FRAME_WIDTH,  CAM_WIDTH);
                            cap.set(cv::CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT);
                            cap.set(cv::CAP_PROP_FPS, CAM_FPS);
                            cap.set(cv::CAP_PROP_AUTO_EXPOSURE, CAM_AUTO_EXPOSURE_DISABLE); // 手动曝光
                            cap.set(cv::CAP_PROP_EXPOSURE, 400);  // 曝光值，范围0~2500

                            printf("cam opened: %dx%d @ %.0f fps\n",
                                   (int)cap.get(cv::CAP_PROP_FRAME_WIDTH),
                                   (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT),
                                   cap.get(cv::CAP_PROP_FPS));

                            system_delay_ms(500);  // 等待摄像头稳定

                            // 2. 计算负压电机启动延时（菜单参数duty_left/right_press）
                            // 负压先启动，吸附车身，避免起步抬头
                            uint16_t delayMs = ((duty_left_press + duty_right_press) / 2 - 500.0f) > 0
                                               ? static_cast<uint16_t>((duty_left_press + duty_right_press) / 2 - 500.0f) + 500U
                                               : 1U;

                            printf("已发车!\n");
                            runFlag = true;  // 置运行标志，下一周期进入图像处理

                            // 启动负压电机（吸尘/吸附）
                            esc_pwm.set_duty(static_cast<uint16_t>(duty_right_press));
                            system_delay_ms(delayMs);  // 延时让负压稳定

                            program_exiting = false;  // 清除退出标志，允许PIT控制电机
                        }
                    }
                    keyOld = keyValue;
                    system_delay_ms(10);  // 等待发车时10ms轮询
                }
            }
            break;
        }
    }

    return 0;
}