cmake_minimum_required(VERSION 3.24)
project(DanSim VERSION 0.7.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Auto-enable Apple MLX only on macOS Apple Silicon (arm64); fallback to Universal CPU elsewhere
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
    option(DANSIM_ENABLE_MLX "Enable Apple MLX (Metal) backend" ON)
else()
    option(DANSIM_ENABLE_MLX "Enable Apple MLX (Metal) backend" OFF)
endif()

include(FetchContent)

FetchContent_Declare(
    json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3
)
FetchContent_MakeAvailable(json)

if(DANSIM_ENABLE_MLX)
    FetchContent_Declare(
        mlx
        GIT_REPOSITORY https://github.com/ml-explore/mlx.git
        GIT_TAG main
    )
    set(MLX_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(MLX_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(MLX_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(mlx)
endif()

add_library(dansim_core
    src/symbolic_engine.cpp
    src/cpu_engine.cpp
    src/mlx_engine.cpp
    src/explainer_engine.cpp
)
target_include_directories(dansim_core PUBLIC include)
target_link_libraries(dansim_core PUBLIC nlohmann_json::nlohmann_json)

if(DANSIM_ENABLE_MLX)
    target_link_libraries(dansim_core PUBLIC mlx)
    target_compile_definitions(dansim_core PUBLIC DANSIM_HAS_MLX=1)
endif()

add_executable(dansim src/main.cpp)
target_link_libraries(dansim PRIVATE dansim_core)

install(TARGETS dansim DESTINATION bin)
