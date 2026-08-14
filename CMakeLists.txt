cmake_minimum_required(VERSION 3.20)
project(VisualCad)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(cad cad.cpp /Users/divayagarwal/libigl/build/_deps/glad-src/src/glad.c)
target_include_directories(cad PRIVATE
	/Users/divayagarwal/libigl/include
	/opt/homebrew/include/eigen3
	/Users/divayagarwal/libigl/build/_deps/glad-src/include
	 /opt/homebrew/include
)

target_link_libraries(cad PRIVATE
    /opt/homebrew/lib/libglfw.dylib
    "-framework OpenGL"
)
