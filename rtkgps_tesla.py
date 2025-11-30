#!/usr/bin/env python
# This is the data collection script for the RTK GPS logger for Tesla

import serial
import os
import time
from datetime import datetime
import signal
import sys


class UBXParser:
    """Parser for u-blox UBX protocol messages"""
    SYNC1 = 0xB5
    SYNC2 = 0x62

    # Message classes
    CLASS_NAV = 0x01

    # NAV message IDs
    NAV_PVT = 0x07
    NAV_HPPOSLLH = 0x14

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

        data = {
            'iTOW': int.from_bytes(payload[0:4], byteorder='little'),
            'year': int.from_bytes(payload[4:6], byteorder='little'),
            'month': payload[6],
            'day': payload[7],
            'hour': payload[8],
            'min': payload[9],
            'sec': payload[10],
            'valid': payload[11],
            'fixType': payload[20],
            'lat': int.from_bytes(payload[28:32], byteorder='little', signed=True) * 1e-7,
            'lon': int.from_bytes(payload[24:28], byteorder='little', signed=True) * 1e-7,
            'height': int.from_bytes(payload[32:36], byteorder='little', signed=True),
            'hAcc': int.from_bytes(payload[40:44], byteorder='little'),
            'vAcc': int.from_bytes(payload[44:48], byteorder='little'),
        }
        return data

    def parse_nav_hpposllh(self, payload):
        """Parse NAV-HPPOSLLH message (High Precision Position)"""
        if len(payload) < 36:
            return None

        lat = int.from_bytes(payload[8:12], byteorder='little', signed=True)
        lat_hp = payload[12]
        lon = int.from_bytes(payload[12:16], byteorder='little', signed=True)
        lon_hp = payload[13]

        lat_full = lat * 1e-7 + lat_hp * 1e-9
        lon_full = lon * 1e-7 + lon_hp * 1e-9

        data = {
            'iTOW': int.from_bytes(payload[0:4], byteorder='little'),
            'lat': lat_full,
            'lon': lon_full,
            'height': int.from_bytes(payload[16:20], byteorder='little', signed=True),
            'hAcc': int.from_bytes(payload[24:28], byteorder='little'),
            'vAcc': int.from_bytes(payload[28:32], byteorder='little'),
        }
        return data

    def process_buffer(self):
        """Process buffered data to extract UBX messages"""
        while len(self.buffer) >= 8:
            if self.buffer[0] != self.SYNC1 or self.buffer[1] != self.SYNC2:
                self.buffer.pop(0)
                continue

            msg_class = self.buffer[2]
            msg_id = self.buffer[3]
            length = int.from_bytes(self.buffer[4:6], byteorder='little')
            msg_length = 8 + length

            if len(self.buffer) < msg_length:
                break

            payload = self.buffer[6:6 + length]
            ck_a = self.buffer[6 + length]
            ck_b = self.buffer[6 + length + 1]

            calc_ck_a, calc_ck_b = self.calculate_checksum(self.buffer[2:6 + length])
            if ck_a == calc_ck_a and ck_b == calc_ck_b:
                parsed_data = self.parse_message(msg_class, msg_id, payload)
                if parsed_data:
                    self.buffer = self.buffer[msg_length:]
                    return msg_class, msg_id, parsed_data

            self.buffer.pop(0)

        return None, None, None


class RTKGPSLogger:
    """Simple RTK GPS logger that only records GPS data"""

    def __init__(self):
        # Create directory for recordings
        start_time = datetime.now()
        self.dir_name = "rtk_recordings/%s/" % start_time.strftime("%m_%d_%Y%_H_%M_%S")
        os.makedirs(self.dir_name, exist_ok=True)

        # Initialize RTK GPS connection settings
        self.rtk_gps_port = '/dev/cu.usbmodem21301'  # Adjust port as needed
        self.rtk_gps_baud = 38400
        self.rtk_gps_serial = None
        self.running = True

        # Open log file
        self.rtk_gps_log = open(os.path.join(self.dir_name, "rtk_gps.txt"), "w")
        self.rtk_gps_log.write("timestamp,msg_type,latitude,longitude,height,h_accuracy,v_accuracy,fix_type\n")

        # Setup signal handler for graceful shutdown
        signal.signal(signal.SIGINT, self.signal_handler)

        # Initialize RTK GPS connection
        self.setup_rtk_gps()

    def signal_handler(self, signum, frame):
        """Handle Ctrl+C gracefully"""
        print("\nShutting down RTK GPS logger...")
        self.running = False

    def setup_rtk_gps(self):
        """Sets up the RTK GPS connection"""
        try:
            self.rtk_gps_serial = serial.Serial(
                port=self.rtk_gps_port,
                baudrate=self.rtk_gps_baud,
                timeout=1.0,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE
            )
            print(f"Connected to RTK GPS on {self.rtk_gps_port}")
            self.ubx_parser = UBXParser()

        except serial.SerialException as e:
            print(f"Failed to connect to RTK GPS: {e}")
            self.rtk_gps_serial = None
            sys.exit(1)

    def update_rtk_gps(self):
        """Reads and processes UBX protocol messages"""
        if not self.rtk_gps_serial or not self.rtk_gps_serial.is_open:
            return

        try:
            if self.rtk_gps_serial.in_waiting:
                data = self.rtk_gps_serial.read(self.rtk_gps_serial.in_waiting)
                self.ubx_parser.buffer.extend(data)

                while True:
                    msg_class, msg_id, parsed_data = self.ubx_parser.process_buffer()
                    if not parsed_data:
                        break

                    timestamp = time.time()
                    if msg_class == UBXParser.CLASS_NAV:
                        msg_type = "NAV-PVT" if msg_id == UBXParser.NAV_PVT else "NAV-HPPOSLLH"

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

                        message = (f"{int(timestamp)},{msg_type},{parsed_data['lat']:.9f},"
                                   f"{parsed_data['lon']:.9f},{parsed_data['height'] / 1000.0:.3f},"
                                   f"{parsed_data['hAcc'] / 1000.0:.3f},{parsed_data['vAcc'] / 1000.0:.3f},{fix_type}\n")

                        print(message, end='')  # Print to console for monitoring
                        self.rtk_gps_log.write(message)
                        self.rtk_gps_log.flush()

        except serial.SerialException as e:
            print(f"RTK GPS read error: {e}")
            self.running = False

    def run(self):
        """Main loop for the RTK GPS logger"""
        print("RTK GPS logger started. Press Ctrl+C to stop.")

        try:
            while self.running:
                self.update_rtk_gps()
                time.sleep(0.1)  # 10 Hz update rate

        finally:
            if self.rtk_gps_serial:
                self.rtk_gps_serial.close()
            self.rtk_gps_log.close()
            print("RTK GPS logger shutdown complete")


if __name__ == '__main__':
    logger = RTKGPSLogger()
    logger.run()