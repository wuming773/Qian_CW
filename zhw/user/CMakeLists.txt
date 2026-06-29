# 包含交叉编译工具链（保持在最顶部）
include(cross.cmake)

# 设置CMake的最低版本要求
cmake_minimum_required(VERSION 3.5.0)

# 基础路径与项目名称配置
set(CURRENT_DIR ${CMAKE_CURRENT_LIST_DIR})
get_filename_component(PARENT_PARENT_DIR ${CURRENT_DIR}/.. ABSOLUTE)
get_filename_component(PROJ_NAME ${PARENT_PARENT_DIR} NAME)
message("Parent parent folder name: ${PROJ_NAME}")

# 项目名称
project(${PROJ_NAME} VERSION 0.1.0 LANGUAGES C CXX)

# 编译参数
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD_REQUIRED ON)

# 龙芯LoongArch适配
set(COMMON_FLAGS "-O3 -march=loongarch64 -mtune=loongarch64 -fPIC -ffunction-sections -fdata-sections -Wall")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${COMMON_FLAGS} -pthread")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${COMMON_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,--gc-sections")

# OpenCV依赖配置
set(CMAKE_PREFIX_PATH "/opt/ls_2k0300_env/opencv_4_10_build")
find_package(OpenCV REQUIRED)
message(STATUS "OpenCV_INCLUDE: ${OpenCV_INCLUDE_DIRS}, OpenCV_LIBS: ${OpenCV_LIBS}")

# 指定NCNN安装路径
set(NCNN_ROOT /home/yems/install)
include_directories(${NCNN_ROOT}/include)
set(NCNN_LIB_FILE "/home/ros/install/lib/libncnn.so.1")

# 头文件路径
include_directories(
        ${OpenCV_INCLUDE_DIRS}
        ../user
        ../code/inc
        ../../libraries/zf_common
        ../../libraries/zf_driver
        ../../libraries/zf_components/seekfree_assistant
        ../../libraries/zf_device
)

# 业务源文件
aux_source_directory(../user DIR_SRCS)
aux_source_directory(../code/src DIR_SRCS)
aux_source_directory(../../libraries/zf_common DIR_SRCS)
aux_source_directory(../../libraries/zf_driver DIR_SRCS)
aux_source_directory(../../libraries/zf_components/seekfree_assistant DIR_SRCS)
aux_source_directory(../../libraries/zf_device DIR_SRCS)

# 生成可执行文件 & 配置属性
add_executable(${PROJ_NAME} ${DIR_SRCS})
set_target_properties(${PROJ_NAME} PROPERTIES
        INSTALL_RPATH "/opt/ls_2k0300_env/opencv_4_10_build/lib"
        BUILD_WITH_INSTALL_RPATH ON
)

# 链接依赖库
target_link_libraries(
        ${PROJ_NAME}
        ${OpenCV_LIBS}
        ${NCNN_LIB_FILE}
)
