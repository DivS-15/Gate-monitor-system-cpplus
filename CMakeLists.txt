cmake_minimum_required(VERSION 3.16)
project(gate_monitor LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

add_executable(gate_monitor
    src/main.cpp
    src/detector/detector.cpp
    src/tracking/tracker.cpp
    src/alert/alert.cpp
)

target_include_directories(gate_monitor PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    src
)

target_link_libraries(gate_monitor PRIVATE ${OpenCV_LIBS})

# --- Tests ---
find_package(GTest REQUIRED)
enable_testing()

add_executable(test_detector
    tests/test_detector.cpp
    src/detector/detector.cpp
)

target_include_directories(test_detector PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    src
)

target_link_libraries(test_detector PRIVATE ${OpenCV_LIBS} GTest::gtest_main)

add_test(NAME DetectorTests COMMAND test_detector)
