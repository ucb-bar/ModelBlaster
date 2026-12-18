cmake_minimum_required(VERSION 3.20.0)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(conv0_lo_ubench)

target_sources(app PRIVATE ${CMAKE_CURRENT_LIST_DIR}/src/main.c)
# The load-once kernel under test is included from the ModelBlaster backend.
# Defaults to this checkout; pass -DMODELBLASTER_DIR=... to use another.
set(MODELBLASTER_DIR "${CMAKE_CURRENT_LIST_DIR}/.." CACHE PATH "ModelBlaster checkout")
target_include_directories(app PRIVATE ${MODELBLASTER_DIR})
zephyr_link_libraries(-Wl,--no-relax)
