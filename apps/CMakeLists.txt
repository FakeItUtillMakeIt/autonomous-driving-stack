add_executable(driving_app driving_app/main.cpp)
target_link_libraries(driving_app PRIVATE lidar_nodes)

# Keep both the previous build target and command available to existing users.
add_custom_command(TARGET driving_app POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E create_symlink "$<TARGET_FILE_NAME:driving_app>"
            "$<TARGET_FILE_DIR:driving_app>/lidar_app${CMAKE_EXECUTABLE_SUFFIX}"
    VERBATIM)
add_custom_target(lidar_app DEPENDS driving_app)

if(BUILD_TESTING)
    add_test(NAME driving_app_help COMMAND driving_app --help)
    add_test(NAME lidar_app_compat COMMAND "$<TARGET_FILE_DIR:driving_app>/lidar_app${CMAKE_EXECUTABLE_SUFFIX}" --help)
    set_tests_properties(driving_app_help lidar_app_compat PROPERTIES
        WORKING_DIRECTORY "${PROJECT_BINARY_DIR}" PASS_REGULAR_EXPRESSION "Usage: driving_app")
endif()

if(WITH_PLANNER AND SQLite3_FOUND)
    add_executable(navigation_sim navigation_sim/main.cpp)
    target_link_libraries(navigation_sim PRIVATE lidar_nodes)
endif()
