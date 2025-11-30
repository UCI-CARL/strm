#!/usr/bin/env python
# This is the data collection script for the Jackal robot. It records all sensor data including RTK GPS and onboard camera frames

import cv2
import keyboard
import pickle
import time
from datetime import datetime
import rospy
import sys
import copy
import numpy as np
import tf
import os
from os.path import exists
from geometry_msgs.msg import Twist
from jackal_msgs.msg import Feedback, Status
from sensor_msgs.msg import NavSatFix, MagneticField, LaserScan, Imu, Image
from nav_msgs.msg import Odometry
from cv_bridge import CvBridge
import io
import serial
import pynmea2


class UBXParser:
    """
    Parser for u-blox UBX protocol messages
    """
    # UBX Protocol sync chars
    SYNC1 = 0xB5
    SYNC2 = 0x62

    # Common message classes
    CLASS_NAV = 0x01  # Navigation Results
    CLASS_RXM = 0x02  # Receiver Manager Messages
    CLASS_INF = 0x04  # Information Messages
    CLASS_ACK = 0x05  # Ack/Nak Messages
    CLASS_CFG = 0x06  # Configuration Input Messages
    CLASS_MON = 0x0A  # Monitoring Messages

    # Common NAV message IDs
    NAV_PVT = 0x07  # Navigation Position Velocity Time Solution
    NAV_STATUS = 0x03  # Receiver Navigation Status
    NAV_DOP = 0x04  # Dilution of precision
    NAV_HPPOSLLH = 0x14  # High Precision Position

    def __init__(self):
        self.buffer = bytearray()

    def calculate_checksum(self, message):
        """Calculate UBX checksum"""
        ck_a = 0
        ck_b = 0
        for byte in message:
            ck_a = (ck_a + byte) & 0xFF
            ck_b = (ck_b + ck_a) & 0xFF
        return ck_a, ck_b

    def parse_message(self, msg_class, msg_id, payload):
        """Parse different UBX message types"""
        if msg_class == self.CLASS_NAV:
            if msg_id == self.NAV_PVT:
                return self.parse_nav_pvt(payload)
            elif msg_id == self.NAV_HPPOSLLH:
                return self.parse_nav_hpposllh(payload)
        return None

    def parse_nav_pvt(self, payload):
        """Parse NAV-PVT message"""
        if len(payload) < 92:  # NAV-PVT is 92 bytes
            return None

        # Convert bytes to int/float values according to UBX protocol
        data = {
            'iTOW': int.from_bytes(payload[0:4], byteorder='little'),
            'year': int.from_bytes(payload[4:6], byteorder='little'),
            'month': payload[6],
            'day': payload[7],
            'hour': payload[8],
            'min': payload[9],
            'sec': payload[10],
            'valid': payload[11],
            'tAcc': int.from_bytes(payload[12:16], byteorder='little'),
            'nano': int.from_bytes(payload[16:20], byteorder='little', signed=True),
            'fixType': payload[20],
            'flags': payload[21],
            'lat': int.from_bytes(payload[28:32], byteorder='little', signed=True) * 1e-7,
            'lon': int.from_bytes(payload[24:28], byteorder='little', signed=True) * 1e-7,
            'height': int.from_bytes(payload[32:36], byteorder='little', signed=True),
            'hMSL': int.from_bytes(payload[36:40], byteorder='little', signed=True),
            'hAcc': int.from_bytes(payload[40:44], byteorder='little'),
            'vAcc': int.from_bytes(payload[44:48], byteorder='little'),
        }
        return data

    def parse_nav_hpposllh(self, payload):
        """Parse NAV-HPPOSLLH message (High Precision Position)"""
        if len(payload) < 36:  # NAV-HPPOSLLH is 36 bytes
            return None

        # High precision position combines regular and high precision fields
        lat = int.from_bytes(payload[8:12], byteorder='little', signed=True)
        lat_hp = payload[12]
        lon = int.from_bytes(payload[12:16], byteorder='little', signed=True)
        lon_hp = payload[13]

        # Combine regular and high precision parts
        lat_full = lat * 1e-7 + lat_hp * 1e-9
        lon_full = lon * 1e-7 + lon_hp * 1e-9

        data = {
            'iTOW': int.from_bytes(payload[0:4], byteorder='little'),
            'lat': lat_full,
            'lon': lon_full,
            'height': int.from_bytes(payload[16:20], byteorder='little', signed=True),
            'hMSL': int.from_bytes(payload[20:24], byteorder='little', signed=True),
            'hAcc': int.from_bytes(payload[24:28], byteorder='little'),
            'vAcc': int.from_bytes(payload[28:32], byteorder='little'),
        }
        return data

    def process_buffer(self):
        """Process buffered data to extract UBX messages"""
        while len(self.buffer) >= 8:  # Minimum message length (header + class + id + length + checksum)
            # Look for sync chars
            if self.buffer[0] != self.SYNC1 or self.buffer[1] != self.SYNC2:
                self.buffer.pop(0)
                continue

            # Get message class and ID
            msg_class = self.buffer[2]
            msg_id = self.buffer[3]

            # Get payload length
            length = int.from_bytes(self.buffer[4:6], byteorder='little')

            # Check if we have the full message
            msg_length = 8 + length  # Header + payload + checksum
            if len(self.buffer) < msg_length:
                break

            # Extract payload and checksums
            payload = self.buffer[6:6 + length]
            ck_a = self.buffer[6 + length]
            ck_b = self.buffer[6 + length + 1]

            # Verify checksum
            calc_ck_a, calc_ck_b = self.calculate_checksum(self.buffer[2:6 + length])
            if ck_a == calc_ck_a and ck_b == calc_ck_b:
                # Parse the message
                parsed_data = self.parse_message(msg_class, msg_id, payload)
                if parsed_data:
                    # Remove processed message from buffer
                    self.buffer = self.buffer[msg_length:]
                    return msg_class, msg_id, parsed_data

            # Invalid checksum, remove sync char and continue
            self.buffer.pop(0)

        return None, None, None


class JackalController:
    """
    Script to record all current sensor data including RTK GPS. Should be run from within Jackal.
    """

    def __init__(self):
        # Publishing rate
        self.rate = rospy.Rate(10)

        # GPS Members
        self.gps_readings = []
        self.latitude = None
        self.longitude = None
        self.heading = None

        self.has_calibrated = False
        self.last_heading_i = 0

        self.bridge = CvBridge()

        # Create directory for recordings
        start_time = datetime.now()
        self.dir_name = "recordings/%s/" % start_time.strftime("%m_%d_%Y%_H_%M_%S")
        os.makedirs(self.dir_name)

        # Initialize video writer and log files
        self.cv2_vid = cv2.VideoWriter(self.dir_name + 'video.avi',
                                       cv2.VideoWriter_fourcc(*'DIVX'), 25, (1536, 1024))

        # Open all log files
        self.frame_log = open(self.dir_name + "frame_log.txt", "w")
        self.gps_log = open(self.dir_name + "gps_log.txt", "w")
        self.heading_log = open(self.dir_name + "heading_log.txt", "w")
        self.imu_log = open(self.dir_name + "imu_log.txt", "w")
        self.odom_log = open(self.dir_name + "odom_log.txt", "w")

        # Replace multiple RTK GPS log files with a single one
        self.rtk_gps_log = open(self.dir_name + "rtk_gps.txt", "w")
        # Write header for consolidated RTK GPS log
        self.rtk_gps_log.write("timestamp,msg_type,latitude,longitude,height,h_accuracy,v_accuracy,fix_type\n")

        # Initialize RTK GPS connection
        self.rtk_gps_port = '/dev/ttyACM0'
        self.rtk_gps_baud = 38400
        self.rtk_gps_serial = None

        # Initialize all listeners
        self.createSimpleDriver()
        self.createGpsListener()
        self.createCameraListener()
        self.createIMUListener()
        self.createOdomListener()
        self.createRTKGpsListener()

    def createRTKGpsListener(self):
        """Creates connection to RTK GPS over serial with UBX protocol"""
        try:
            self.rtk_gps_serial = serial.Serial(
                port=self.rtk_gps_port,
                baudrate=self.rtk_gps_baud,
                timeout=1.0,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE
            )
            rospy.loginfo(f"Connected to RTK GPS on {self.rtk_gps_port}")

            # Initialize UBX parser
            self.ubx_parser = UBXParser()

            # Start the RTK GPS reading thread
            rospy.Timer(rospy.Duration(0.1), self.updateRTKGps)

        except serial.SerialException as e:
            rospy.logerr(f"Failed to connect to RTK GPS: {e}")
            self.rtk_gps_serial = None

    def updateRTKGps(self, event):
        """Reads and processes UBX protocol messages"""
        if not self.rtk_gps_serial:
            return

        try:
            # Read available data
            if self.rtk_gps_serial.in_waiting:
                data = self.rtk_gps_serial.read(self.rtk_gps_serial.in_waiting)
                self.ubx_parser.buffer.extend(data)

                # Process all complete messages in buffer
                while True:
                    msg_class, msg_id, parsed_data = self.ubx_parser.process_buffer()
                    if not parsed_data:
                        break

                    # Log parsed data in a single format
                    timestamp = rospy.Time.now().secs
                    if msg_class == UBXParser.CLASS_NAV:
                        msg_type = "NAV-PVT" if msg_id == UBXParser.NAV_PVT else "NAV-HPPOSLLH"
                        # Get fix type description
                        fix_type = "Unknown"
                        if msg_id == UBXParser.NAV_PVT and 'fixType' in parsed_data:
                            fix_types = {
                                0: "No Fix",
                                1: "Dead Reckoning",
                                2: "2D Fix",
                                3: "3D Fix",
                                4: "GNSS + Dead Reckoning",
                                5: "Time Only Fix",
                                6: "RTK Float",
                                7: "RTK Fixed"
                            }
                            fix_type = fix_types.get(parsed_data['fixType'], "Unknown")

                        message = (f"{timestamp},{msg_type},{parsed_data['lat']:.9f},"
                                   f"{parsed_data['lon']:.9f},{parsed_data['height'] / 1000.0:.3f},"
                                   f"{parsed_data['hAcc'] / 1000.0:.3f},{parsed_data['vAcc'] / 1000.0:.3f},{fix_type}\n")
                        print(message)
                        self.rtk_gps_log.write(message)
                        self.rtk_gps_log.flush()

        except serial.SerialException as e:
            rospy.logerr(f"RTK GPS read error: {e}")

    def createSimpleDriver(self):
        """
        Creates publisher for making drive commands
        """
        self.drivernode = rospy.Publisher('cmd_vel', Twist, queue_size=10)

    def awaitReadings(self):
        """
        Halts everything until there is successful data from each topic
        """
        print("Waiting for readings..")

        print("Waiting for heading...")
        while (self.heading is None):
            time.sleep(1)
        print("DONE")

    def createOdomListener(self):
        print("Creating Odom listener")
        self.odomnode = rospy.Subscriber('/odometry/filtered', Odometry, self.updateOdom)

    def updateOdom(self, data):
        self.odom_log.write("%r,%r,%r,%r,%r,%r,%r,%r,%r,%r,%r,%r,%r,%r\n" % (
            data.header.stamp.secs,
            data.pose.pose.position.x, data.pose.pose.position.y, data.pose.pose.position.z,
            data.pose.pose.orientation.x, data.pose.pose.orientation.y,
            data.pose.pose.orientation.z, data.pose.pose.orientation.w,
            data.twist.twist.linear.x, data.twist.twist.linear.y, data.twist.twist.linear.z,
            data.twist.twist.angular.x, data.twist.twist.angular.y, data.twist.twist.angular.z))

    def createIMUListener(self):
        print("Creating IMU listeners (heading and mag)")
        self.headingnode = rospy.Subscriber('/gx5/mag', MagneticField, self.updateHeading)
        self.imunode = rospy.Subscriber('/gx5/imu/data', Imu, self.updateimu)

    def updateimu(self, data):
        self.imu_log.write("%r,%r,%r,%r,%r,%r,%r,%r,%r,%r,%r\n" % (
            data.header.stamp.secs,
            data.orientation.x, data.orientation.y, data.orientation.z, data.orientation.w,
            data.angular_velocity.x, data.angular_velocity.y, data.angular_velocity.z,
            data.linear_acceleration.x, data.linear_acceleration.y, data.linear_acceleration.z))

    def updateHeading(self, data):
        """
        Handles Heading data
        """
        self.headingdata = data

        x = data.magnetic_field.x
        y = data.magnetic_field.y
        yaw = np.arctan2(y, x)

        # only use the calibration lists after calibration
        if self.has_calibrated:
            start_i = max(0, self.last_heading_i - 30)
            for i, v in enumerate(self.uncalib_i[start_i:]):
                if v < yaw:
                    continue
                yaw = self.calib_o[i + start_i]
                self.last_heading_i = i + start_i
                break

        if self.has_calibrated:
            declination_bias = np.radians(270.0)
            yaw += declination_bias
            if yaw < 0:
                yaw += 2 * np.pi
            if yaw > 2 * np.pi:
                yaw -= 2 * np.pi
        self.heading = yaw
        self.heading_log.write("%r,%r\n" % (data.header.stamp.secs, self.heading))

    def calibHeading(self):
        """
        Calibrates heading from magnetometer / compass sensor.
        Slowly rotates 360 degrees in place using magnetometer signal.
        Calculates ground truth mapping of mag signal to physical
        heading using deg/sec from slow in-place circle.
        """
        print("starting yaw/heading/magnetometer calibration!")
        # wait for any filter time-lag efx to settle
        time.sleep(1)
        start_yaw = self.heading
        turn_speed = 0.2
        msg = self.makeTwist(0, 0, 0, 0, 0, turn_speed)
        # slowly turn until same heading/yaw
        time_elapsed = 0
        start_t = time.time()
        yaws = []
        while abs(start_yaw - self.heading) > 0.01 or time_elapsed < 5:
            self.drivernode.publish(msg)
            new_time_elapsed = time.time() - start_t
            # don't save more than ~10 messages a second
            if new_time_elapsed - time_elapsed < 0.1:
                continue
            time_elapsed = new_time_elapsed
            yaws.append([self.heading, time_elapsed])
        rad_per_sec = 2 * np.pi / time_elapsed

        # parallel arrays
        self.uncalib_i = []
        self.calib_o = []
        for y in yaws:
            mapped_y = start_yaw + rad_per_sec * y[1]
            if mapped_y > np.pi:
                mapped_y -= 2 * np.pi
            self.uncalib_i.append(y[0])
            self.calib_o.append(mapped_y)

        print("number of calibration points: " + str(len(yaws)))
        # sort then in such a way to keep them parallel lists
        self.uncalib_i, self.calib_o = (list(l) for l in zip(*sorted(zip(self.uncalib_i, self.calib_o))))
        self.has_calibrated = True

    def makeTwist(self, lx, ly, lz, ax, ay, az):
        """
        Creates a "Twist" message readable by Jackal
            lx, ly, lz: linear speed in x, y, and z directions
            ax, ay, az: angular speed in x, y, and z directions
        """
        msg = Twist()
        msg.linear.x = lx
        msg.linear.y = ly
        msg.linear.z = lz
        msg.angular.x = ax
        msg.angular.y = ay
        msg.angular.z = az
        return msg

    def createGpsListener(self):
        """
        Creates node that subscribes to the Jackal GPS topic
        """
        self.gpsnode = rospy.Subscriber('novatel/fix/', NavSatFix, self.updateGps)

    def updateGps(self, data):
        """
        Callback to handle GPS data upon arrival
        """
        self.longitude = data.longitude
        self.latitude = data.latitude
        self.altitude = data.altitude
        self.gps_log.write("%r,%r,%r,%r\n" % (data.header.stamp.secs,
                                              data.latitude, data.longitude, data.altitude))

    def createCameraListener(self):
        """
        Creates node that subscribes to the Jackal camera topic
        """
        self.camera = rospy.Subscriber('camera/image_raw/', Image, self.updateCamera)

    def updateCamera(self, data):
        """
        Callback to handle Camera data upon arrival
        """
        timestamp = data.header.stamp.secs
        img = self.bridge.imgmsg_to_cv2(data, 'bgr8')
        self.cv2_vid.write(img)
        self.frame_log.write(str(timestamp) + "\n")

    def unregisterAll(self):
        """
        Stops all nodes. Closes all files and connections.
        """
        print("Unregistering Nodes")
        self.gpsnode.unregister()
        self.headingnode.unregister()
        self.drivernode.unregister()

        print("Saving video")
        self.cv2_vid.release()

        print("Closing log files")
        self.frame_log.close()
        self.gps_log.close()
        self.heading_log.close()
        self.imu_log.close()
        self.odom_log.close()

        if self.rtk_gps_serial:
            print("Closing RTK GPS connection")
            self.rtk_gps_serial.close()
            self.rtk_gps_log.close()

        print("Done")

if __name__ == '__main__':
    try:
        rospy.init_node('controller', anonymous=True)
        controller = JackalController()
        controller.awaitReadings()

        if os.path.exists("calib.pkl"):
            with open("calib.pkl", "rb") as f:
                a = pickle.load(f, encoding='bytes')
                controller.uncalib_i = a[0]
                controller.calib_o = a[1]
                controller.has_calibrated = True
        else:
            controller.calibHeading()
            with open("calib.pkl", "wb") as f:
                pickle.dump([controller.uncalib_i, controller.calib_o], f)

        i = None
        while i != 'x':
            i = input('x to quit')
        controller.unregisterAll()

    except rospy.ROSInterruptException:
        pass