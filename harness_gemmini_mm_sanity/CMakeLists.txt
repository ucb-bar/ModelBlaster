cmake_minimum_required(VERSION 3.20.0)
# prj.conf is shared with harness_conv0_lo (identical).
set(CONF_FILE ${CMAKE_CURRENT_LIST_DIR}/../harness_conv0_lo/prj.conf)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(gemmini_mm_sanity)

target_sources(app PRIVATE ${CMAKE_CURRENT_LIST_DIR}/src/main.c)
zephyr_link_libraries(-Wl,--no-relax)
