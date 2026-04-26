import cv2
import os
path = 'output/hog_svm_kalman_fixed/result.avi'
cap = cv2.VideoCapture(path)
is_opened = cap.isOpened()
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
file_size = os.path.getsize(path) if os.path.exists(path) else 0
print(f'isOpened: {is_opened}')
print(f'Frame Count: {frame_count}')
print(f'FPS: {fps}')
print(f'Width: {width}')
print(f'Height: {height}')
print(f'File Size: {file_size} bytes')
cap.release()
