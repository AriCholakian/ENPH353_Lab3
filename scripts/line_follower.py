#!/usr/bin/env python3

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge, CvBridgeError
from std_msgs.msg import Float64


class LineFollower:
    def __init__(self):
        rospy.init_node('line_follower', anonymous=True)
        
        self.bridge = CvBridge()
        
        self.kp = 0.005 
        self.ki = 0.0001
        self.kd = 0.002 
        
        self.previous_error = 0.0
        self.integral = 0.0
        self.last_time = rospy.Time.now()
        
        self.linear_speed = 0.2
        self.max_angular_speed = 1.0 
        
        self.num_rows_to_average = 10
        self.image_center = None 
        
        self.hsv_lower = np.array([80, 110, 0])
        self.hsv_upper = np.array([120, 200, 255])
        
        self.canny_low = 100
        self.canny_high = 200
        
        self.min_white_pixels = 2 # Minimum white pixels in a row to be valid
        
        self.cmd_vel_pub = rospy.Publisher('cmd_vel', Twist, queue_size=1)
        self.error_pub = rospy.Publisher('line_follower/error', Float64, queue_size=1)
        self.image_sub = rospy.Subscriber('rrbot/camera1/image_raw', Image, self.image_callback)

        
    def find_pixel(self, row):
        left = -1
        right = -1
        count = 0
        
        for i in range(row.size):
            if row[i] == 255:
                count += 1
                right = i
                if left == -1:
                    left = i
        
        return left, right, count
    
    def find_averaged_middle(self, frame, N):
        if frame is None or frame.size == 0:
            return None
            
        height = frame.shape[0]
        truncated = frame[-N:, :]
        
        left_sum = 0
        right_sum = 0
        valid_rows = 0
        
        for i in range(N):
            left, right, count = self.find_pixel(truncated[i, :])
            
            if count >= self.min_white_pixels and left != -1 and right != -1:
                left_sum += left
                right_sum += right
                valid_rows += 1
        
        # Need at least half the rows to be valid
        if valid_rows < N / 2:
            rospy.logwarn_throttle(1.0, "Insufficient valid rows for line detection")
            return None
        
        avg_middle = (left_sum / valid_rows + right_sum / valid_rows) / 2.0
        return avg_middle
    
    def process_image(self, cv_image):

        hsv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)
        
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        filtered = cv2.bitwise_and(cv_image, cv_image, mask=mask)
        
        edge = cv2.Canny(filtered, self.canny_low, self.canny_high)
        line_center = self.find_averaged_middle(edge, self.num_rows_to_average)
        
        return line_center
    
    def compute_pid_control(self, error):
        """
        Compute PID control output based on error.
        """
        current_time = rospy.Time.now()
        dt = (current_time - self.last_time).to_sec()
        
        # Avoid division by zero
        if dt <= 0:
            dt = 0.01
        
        p_term = self.kp * error
        
        self.integral += error * dt
        i_term = self.ki * self.integral
        
        derivative = (error - self.previous_error) / dt
        d_term = self.kd * derivative
        
        control = p_term + i_term + d_term
        
        self.previous_error = error
        self.last_time = current_time
        
        return control
    
    def image_callback(self, msg):
        """
        Callback function for image subscriber.
        """
        try:
            # Convert ROS Image message to OpenCV image
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except CvBridgeError as e:
            rospy.logerr(f"CV Bridge Error: {e}")
            return
        
        if self.image_center is None:
            height, width = cv_image.shape[:2]
            self.image_center = width / 2.0
            rospy.loginfo(f"Image center set to: {self.image_center}")
        
        line_center = self.process_image(cv_image)
        
        twist = Twist()
        
        error = line_center - self.image_center
        angular_velocity = -self.compute_pid_control(error)  # Negative to turn towards line
        
        angular_velocity = np.clip(angular_velocity, -self.max_angular_speed, self.max_angular_speed)
        
        twist.linear.x = self.linear_speed
        twist.angular.z = angular_velocity
        
        # Publish velocity command
        self.cmd_vel_pub.publish(twist)
    
    def run(self):
        rospy.spin()

if __name__ == '__main__':
    try:
        node = LineFollower()
        node.run()
    except rospy.ROSInterruptException:
        pass