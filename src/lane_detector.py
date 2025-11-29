import cv2
import numpy as np

class LaneDetector:
    def __init__(self, width=640, height=360):
        self.width = width
        self.height = height
        # Parameters
        self.canny_low = 50
        self.canny_high = 150
        self.gauss_ksize = (5,5)
        self.hough_rho = 1
        self.hough_theta = np.pi/180
        self.hough_threshold = 20
        self.min_line_len = 20
        self.max_line_gap = 30

    def grayscale(self, img):
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    def gaussian_blur(self, img):
        return cv2.GaussianBlur(img, self.gauss_ksize, 0)

    def canny(self, img):
        return cv2.Canny(img, self.canny_low, self.canny_high)

    def region_of_interest(self, img):
        mask = np.zeros_like(img)
        # polygon for a trapezoid covering the lower half of the frame
        h, w = img.shape[:2]
        polygons = np.array([[
            (int(0.1*w), h),
            (int(0.45*w), int(0.6*h)),
            (int(0.55*w), int(0.6*h)),
            (int(0.9*w), h)
        ]], dtype=np.int32)
        cv2.fillPoly(mask, polygons, 255)
        masked = cv2.bitwise_and(img, mask)
        return masked

    def average_slope_intercept(self, lines):
        left_lines = []
        right_lines = []
        if lines is None:
            return None, None
        for line in lines:
            for x1,y1,x2,y2 in line:
                if x2==x1:
                    continue
                slope = (y2-y1)/(x2-x1)
                intercept = y1 - slope*x1
                if slope < -0.3:
                    left_lines.append((slope, intercept))
                elif slope > 0.3:
                    right_lines.append((slope, intercept))
        left_lane = None
        right_lane = None
        if left_lines:
            slope, intercept = np.mean(left_lines, axis=0)
            left_lane = self.make_points(slope, intercept)
        if right_lines:
            slope, intercept = np.mean(right_lines, axis=0)
            right_lane = self.make_points(slope, intercept)
        return left_lane, right_lane

    def make_points(self, slope, intercept):
        y1 = self.height
        y2 = int(y1*0.6)
        x1 = int((y1 - intercept) / slope)
        x2 = int((y2 - intercept) / slope)
        return [x1, y1, x2, y2]

    def display_lines(self, img, lines, thickness=10):
        line_img = np.zeros_like(img)
        if lines is not None:
            for x1,y1,x2,y2 in lines:
                cv2.line(line_img, (x1,y1), (x2,y2), (0,255,0), thickness)
        combined = cv2.addWeighted(img, 0.8, line_img, 1, 1)
        return combined

    def process(self, frame):
        gray = self.grayscale(frame)
        blur = self.gaussian_blur(gray)
        edges = self.canny(blur)
        roi = self.region_of_interest(edges)
        lines = cv2.HoughLinesP(roi, self.hough_rho, self.hough_theta, self.hough_threshold,
                                minLineLength=self.min_line_len, maxLineGap=self.max_line_gap)
        left_lane, right_lane = self.average_slope_intercept(lines)
        draw_lines = []
        if left_lane is not None:
            draw_lines.append(left_lane)
        if right_lane is not None:
            draw_lines.append(right_lane)
        output = self.display_lines(frame, draw_lines)
        return output
