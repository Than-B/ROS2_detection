cd ~/ros2_final

# Install dependencies
sudo rosdep init
rosdep update
rosdep install --from-paths src --ignore-src -r -y

# Build ทุก package
colcon build --symlink-install

# Source
source install/setup.bash

# รันทั้งระบบด้วย launch file เดียว
ros2 launch robot_bringup launch.py

# ดูภาพ RGB
source ~/Than/ros2_final/install/setup.bash

ros2 run rqt_image_view rqt_image_view /camera/color/image_raw

# ดูภาพ Depth
source ~/Than/ros2_final/install/setup.bash

ros2 run rqt_image_view rqt_image_view /camera/depth/image_rect_raw