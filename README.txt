============================================================
  智能车视觉Web可视化项目 - 部署与调试指南
============================================================

## 工程目录结构

ingame/
├── sender/                     # 小车端 C++ 代码 (龙芯LoongArch板)
│   ├── CMakeLists.txt          # CMake 交叉编译配置
│   ├── build.sh                # 一键编译 + scp部署脚本
│   ├── pub.cpp                 # 摄像头采集 + UDP分片发送
│   ├── zf_driver_udp.hpp       # 逐飞UDP驱动头文件
│   └── zf_driver_udp.cpp       # 逐飞UDP驱动实现
├── receiver/                   # PC端 Python 代码 (Ubuntu)
│   ├── app.py                  # Flask Web主程序 (多线程)
│   ├── udp_listener.py         # UDP监听 + JPEG帧重组
│   ├── tracker.py              # CSRT跟踪算法
│   └── requirements.txt        # Python依赖
├── web/                        # 浏览器前端
│   └── index.html              # 可视化页面 (内嵌CSS+JS)
└── sub.py                      # 旧的推理代码 (已废弃，保留参考)

## 通信协议

每个UDP数据包格式 (不可修改):
  ┌──────────────┬────────────────────────────┐
  │ 4字节长度头   │  JPEG分片数据 (≤1400字节)   │
  │ uint32 BE    │                            │
  └──────────────┴────────────────────────────┘

- 4字节长度头: JPEG总字节数 (大端序 uint32)
- 数据区: 最多1400字节的JPEG分片
- 接收端根据总长度累积分片，拼合后解码

## 部署步骤

### 1. PC端 Python服务 (先启动)

    cd receiver/
    pip install -r requirements.txt
    python app.py

    启动后:
    - UDP监听 0.0.0.0:8888
    - Flask Web服务 http://0.0.0.0:5000
    - 浏览器打开 http://<PC_IP>:5000

### 2. 小车端 C++发送 (后启动)

    cd sender/
    # 方式一: 交叉编译+部署
    ./build.sh

    # 方式二: 手动编译
    mkdir build && cd build
    cmake .. && make -j16

    部署到板子后运行:
    ssh root@172.20.10.2
    cd /home/root
    ./sender

### 3. 使用流程

    1. 先启动PC端 python app.py
    2. 再启动小车端 ./sender
    3. 浏览器访问 http://<PC_IP>:5000
    4. 在视频画面上按住鼠标左键拖拽框选目标
    5. 松开鼠标自动开始CSRT跟踪
    6. 右侧面板显示水果名称和成熟度
    7. 点击"停止跟踪"按钮或目标驶出画面自动停止

## 配置项

### 小车端 (pub.cpp 宏定义)

    CAMERA_DEVICE   0       摄像头设备号
    FRAME_WIDTH     160     采集宽度
    FRAME_HEIGHT    120     采集高度
    TRANSMIT_FPS    10      传输帧率
    PC_IP           172.20.10.3  PC的WiFi IP
    PC_UDP_PORT     8888    UDP端口
    JPEG_QUALITY    80      JPEG压缩质量(1-100)
    UDP_CHUNK_SIZE  1400    分片大小(不可修改)

### PC端 (udp_listener.py 常量)

    UDP_IP          0.0.0.0
    UDP_PORT        8888
    UDP_CHUNK_SIZE  1400
    FRAME_TIMEOUT   2.0     帧超时(秒)

### 跟踪器 (tracker.py 常量)

    EXIT_MARGIN_RATIO 0.15  目标中心距边缘比例 (网页可调)

## 常见问题排查

### Q1: UDP丢包严重，视频卡顿

    原因: WiFi干扰或信号弱
    方案:
    - 降低 JPEG_QUALITY (60-75) 减少数据量
    - 降低 TRANSMIT_FPS (5-8) 减少包密度
    - 使用5GHz WiFi，靠近路由器
    - 检查是否有其他大流量设备抢占带宽
    - 增加 FRAME_TIMEOUT 容忍短暂丢包

### Q2: 网页视频延迟高 (>500ms)

    原因: 多环节延迟叠加
    方案:
    - 确认JPEG_QUALITY不超过80
    - Flask MJPEG流每帧jpeg质量设为75
    - 检查PC性能 (Python GIL可能瓶颈)
    - 减少浏览器同时打开的标签页
    - 用浏览器DevTools Network标签查看 /video_feed 延迟

### Q3: 网页打开无视频

    原因: UDP未收到数据
    排查:
    1. PC端 python app.py 日志是否显示 "[UDP] 监听 ..."
    2. 小车端 ./sender 日志是否显示发送帧数
    3. PC端 ping 172.20.10.2 (小车IP) 确认网络通
    4. 用 tcpdump 抓包验证:
       sudo tcpdump -i wlan0 udp port 8888 -X

### Q4: 跟踪框不更新或丢失

    原因: CSRT算法对快速移动/遮挡敏感
    方案:
    - 确保目标移动速度不要太快
    - 框选时尽量包含完整目标
    - 调整驶出判定边界 (网页滑块 5%-40%)

### Q5: Flask启动报端口占用

    方案:
    - lsof -i :5000 查看占用进程
    - kill <PID> 杀掉旧进程
    - 或修改 app.py 中 port=5000 为其他端口

### Q6: 交叉编译找不到OpenCV

    确认:
    - /opt/ls_2k0300_env/opencv_4_10_build 路径存在
    - 其中包含 lib/ 和 include/ 目录
    - CMakeLists.txt 中 CMAKE_PREFIX_PATH 路径正确

### Q7: 小车端运行报摄像头错误

    方案:
    - sudo ./sender (可能需要root权限访问 /dev/video0)
    - ls /dev/video* 确认摄像头设备存在
    - 检查是否有其他进程占用摄像头

## YOLO模型扩展预留

    后续集成YOLO时，修改以下位置:
    1. receiver/app.py 中 _random_fruit() 替换为YOLO推理
    2. 新增 yolo_detector.py 模块
    3. 在 tracker_thread 中增加检测逻辑
    4. HTML右侧面板已有水果显示区，直接可用

    通信协议不变，无需修改小车端C++代码。
