import cv2
import numpy as np
import mediapipe as mp
import subprocess

mp_hands = mp.tasks.vision.HandLandmarker
mp_draw = mp.tasks.vision.drawing_utils
mp_hand_connections = mp.tasks.vision.HandLandmarksConnections

base_options = mp.tasks.BaseOptions(model_asset_path = 'thing/hand_landmarker.task')
options = mp.tasks.vision.HandLandmarkerOptions(base_options = base_options, num_hands = 2)
detector = mp_hands.create_from_options(options)

proc = subprocess.Popen(['./build/cad'], stdout = subprocess.PIPE, stdin = subprocess.PIPE)

header = proc.stdout.readline().decode().strip().split()
num_verts, num_faces = int(header[0]), int(header[1])
cx, cy, f, dist = float(header[2]), float(header[3]), float(header[4]), float(header[5])  # new: camera params for back_project

verts = []
verts_3d = []  
for _ in range(num_verts):
    sx, sy, vx, vy, vz = proc.stdout.readline().decode().strip().split()  
    verts.append((float(sx), float(sy)))      
    verts_3d.append((float(vx), float(vy), float(vz)))  
verts = np.array(verts)
verts_3d = np.array(verts_3d)



def kabsch(P,Q):
    P_centered = P - P.mean(axis=0)
    Q_centered = Q - Q.mean(axis=0)
    H = np.dot(P_centered.T, Q_centered) 
    U, _, Vt = np.linalg.svd(H)
    R = np.dot(U, Vt)
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1 
        R = np.dot(U, Vt)
    t = Q.mean(axis=0) - np.dot(R, P.mean(axis=0))
    return R, t


def back_project(px, py, fixed_vz):
    z_depth =  fixed_vz + dist
    mx = (px - cx) * z_depth / f
    my = (cy - py) * z_depth / f
    return np.array([mx, my, fixed_vz])

is_grabbing_right = False
is_grabbing_left = False
grab_map_right = None      
grab_map_left = None       
grab_depth_right = None
grab_depth_left = None
landmark_buffer_right = []
landmark_buffer_left =[]


faces = []
brightness_vals = []
for _ in range(num_faces):
    i1, i2, i3, bval = proc.stdout.readline().decode().strip().split()
    faces.append((int(i1), int(i2), int(i3)))
    brightness_vals.append(float(bval))

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
while True:
    ret, frame = cap.read()
    if ret == False:
        break
    frame = cv2.flip(frame, 1)

    for (i1, i2, i3), bright in zip(faces, brightness_vals):
        pts = np.array([[int(verts[i1][0]), int(verts[i1][1])],
                        [int(verts[i2][0]), int(verts[i2][1])],
                        [int(verts[i3][0]), int(verts[i3][1])]], dtype=np.int32)
        color = (0, int(255 * bright), int(255 * bright))
        cv2.fillPoly(frame, [pts], color)
    
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data = rgb)
    results = detector.detect(mp_image)
    hand_left_points = []
    hand_right_points = []
    hand_right_avg = None
    hand_left_avg = None
    if results.hand_landmarks:
        for landmarks, handedness in zip(results.hand_landmarks, results.handedness):
            h, w = frame.shape[:2]
            points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
            if handedness[0].display_name == 'Left':
                hand_right_points = points
            else:
                hand_left_points = points
            mp_draw.draw_landmarks(frame, landmarks, mp_hand_connections.HAND_CONNECTIONS)
        
    cv2.imshow('Camera', frame)

    r_num_landmarks = 0
    l_num_landmarks = 0
    r_touching = False
    l_touching = False
    hand_names = [
        "Wrist", "Thumb CMC", "Thumb MCP", "Thumb IP", "Thumb tip",
        "Index MCP", "Index PIP", "Index DIP", "Index tip",
        "Middle MCP", "Middle PIP", "Middle DIP", "Middle tip",
        "Ring MCP", "Ring PIP", "Ring DIP", "Ring tip",
        "Pinky MCP", "Pinky PIP", "Pinky DIP", "Pinky tip",
    ]
    
    rti = []
    if len(hand_right_points) > 0:
        landmark_buffer_right.append(np.array(hand_right_points, dtype = float))
        if len(landmark_buffer_right) > 3:
            landmark_buffer_right.pop(0)
        hand_right_avg = np.mean(landmark_buffer_right, axis = 0)
        rpts = hand_right_avg[:, np.newaxis, :]  # (21, 1, 2)
        rdists = np.sqrt(((rpts - verts[np.newaxis, :, :]) ** 2).sum(axis=2))  # (21, N)
        rtouching = (rdists < 20).any(axis=1)
        r_num_landmarks = int(rtouching.sum()) 
        rti = np.where(rtouching)[0].tolist()
        r_touching = r_num_landmarks > 0

    lti = []
    if len(hand_left_points) > 0:
        landmark_buffer_left.append(np.array(hand_left_points, dtype = float))
        if len(landmark_buffer_left) > 3:
            landmark_buffer_left.pop(0)
        hand_left_avg = np.mean(landmark_buffer_left, axis = 0)
        lpts = hand_left_avg[:, np.newaxis, :] 
        ldists = np.sqrt(((lpts - verts[np.newaxis, :, :]) ** 2).sum(axis=2))  
        ltouching = (ldists < 20).any(axis=1)
        l_num_landmarks = int(ltouching.sum())
        lti = np.where(ltouching)[0].tolist()
        l_touching = l_num_landmarks > 0


    
    if len(rti) > 3 and len(lti) ==0 :
        if not is_grabbing_right:
            grab_map_right = {}
            z_sum = 0.0
            for idx in rti:
                z_sum += verts_3d[np.argmin(rdists[idx])][2]
            grab_depth_right = z_sum / len(rti)
            for idx in rti:
                px, py = hand_right_avg[idx]
                grab_map_right[idx] = (back_project(px, py, grab_depth_right), px, py)
            is_grabbing_right = True
        else:
            common = [idx for idx in rti if idx in grab_map_right]
            if len(common) >= 3:
                P_list = []
                Q_list = []
                grab_px_sum = np.array([0.0, 0.0])
                current_px_sum = np.array([0.0, 0.0])
                for idx in common:
                    pos_3d, gpx, gpy = grab_map_right[idx]  
                    P_list.append(pos_3d)
                    grab_px_sum += np.array([float(gpx), float(gpy)])
                    
                    px, py = hand_right_avg[idx]
                    Q_list.append(back_project(px, py, grab_depth_right))
                    current_px_sum += np.array([float(px), float(py)])
                P = np.array(P_list)
                Q = np.array(Q_list)
                R, t = kabsch(P, Q)

                center = P.mean(axis=0)
                center[2] = 0

                grab_centroid = grab_px_sum / len(common)      
                current_centroid = current_px_sum / len(common)
                dx_pixel = current_centroid[0] - grab_centroid[0]
                dy_pixel = grab_centroid[1] - current_centroid[1]
                
                
                angle = np.arccos((np.trace(R) -1)/2) * (180/np.pi)
    
                if (angle > 10 or abs(dx_pixel) > 5 or abs(dy_pixel) > 5):
                    cmd = f"{center[0]} {center[1]} {center[2]}"
                    cmd += f" {R[0][0]} {R[0][1]} {R[0][2]}"
                    cmd += f" {R[1][0]} {R[1][1]} {R[1][2]}"
                    cmd += f" {R[2][0]} {R[2][1]} {R[2][2]}"
                    cmd += f" {dx_pixel} {dy_pixel}\n"
                print("RIGHT:", cmd.strip())  
                proc.stdin.write(cmd.encode())
                proc.stdin.flush()

                # new: read fresh mesh data back from C++
                header = proc.stdout.readline()
                if not header:  # new: pipe error check
                    print("C++ pipe closed")
                    break
                header = header.decode().strip().split()
                nv = int(header[0])
                nf = int(header[1])
                new_verts = []
                new_verts_3d = []
                for _ in range(nv):
                    sx, sy, vx, vy, vz = proc.stdout.readline().decode().strip().split()
                    new_verts.append((float(sx), float(sy)))
                    new_verts_3d.append((float(vx), float(vy), float(vz)))
                verts = np.array(new_verts)     
                verts_3d = np.array(new_verts_3d)  
                new_faces = []
                new_brightness = []
                for _ in range(nf):
                    i1, i2, i3, bval = proc.stdout.readline().decode().strip().split()
                    new_faces.append((int(i1), int(i2), int(i3)))
                    new_brightness.append(float(bval))
                faces = new_faces             
                brightness_vals = new_brightness

                for idx in common:
                    px, py = hand_right_avg[idx]
                    grab_map_right[idx] = (back_project(px, py, grab_depth_right), px, py)

            else:
                is_grabbing_right = False 

    elif is_grabbing_right:
        is_grabbing_right = False  


    if len(lti) > 3 and len(rti) ==0:
        if not is_grabbing_left:
            grab_map_left = {}
            z_sum = 0.0
            for idx in lti:
                z_sum += verts_3d[np.argmin(ldists[idx])][2]
            grab_depth_left = z_sum / len(lti)
            for idx in lti:
                px, py = hand_left_avg[idx]
                grab_map_left[idx] = (back_project(px, py, grab_depth_left), px, py)
            is_grabbing_left = True
        else:
            common = [idx for idx in lti if idx in grab_map_left]
            if len(common) >= 3:
                P_list = []
                Q_list = []
                grab_px_sum = np.array([0.0, 0.0])
                current_px_sum = np.array([0.0, 0.0])
                for idx in common:
                    pos_3d, gpx, gpy = grab_map_left[idx]
                    P_list.append(pos_3d)
                    grab_px_sum += np.array([float(gpx), float(gpy)])
                    
                    closest = np.argmin(ldists[idx])
                    px, py = hand_left_avg[idx]
                    Q_list.append(back_project(px, py, grab_depth_left))
                    current_px_sum += np.array([float(px), float(py)])
                P = np.array(P_list)
                Q = np.array(Q_list)
                R, t = kabsch(P, Q)

                center = P.mean(axis=0)
                center[2] = 0
                grab_centroid = grab_px_sum / len(common)
                current_centroid = current_px_sum / len(common)
                dx_pixel = current_centroid[0] - grab_centroid[0]
                dy_pixel = grab_centroid[1] - current_centroid[1]

                cmd = f"{center[0]} {center[1]} {center[2]}"
                cmd += f" {R[0][0]} {R[0][1]} {R[0][2]}"
                cmd += f" {R[1][0]} {R[1][1]} {R[1][2]}"
                cmd += f" {R[2][0]} {R[2][1]} {R[2][2]}"
                cmd += f" {dx_pixel} {dy_pixel}\n"
                print("LEFT:", cmd.strip())
                proc.stdin.write(cmd.encode())
                proc.stdin.flush()

                header = proc.stdout.readline()
                if not header:
                    print("C++ pipe closed")
                    break
                header = header.decode().strip().split()
                nv = int(header[0])
                nf = int(header[1])
                new_verts = []
                new_verts_3d = []
                for _ in range(nv):
                    sx, sy, vx, vy, vz = proc.stdout.readline().decode().strip().split()
                    new_verts.append((float(sx), float(sy)))
                    new_verts_3d.append((float(vx), float(vy), float(vz)))
                verts = np.array(new_verts)
                verts_3d = np.array(new_verts_3d)
                new_faces = []
                new_brightness = []
                for _ in range(nf):
                    i1, i2, i3, bval = proc.stdout.readline().decode().strip().split()
                    new_faces.append((int(i1), int(i2), int(i3)))
                    new_brightness.append(float(bval))
                faces = new_faces
                brightness_vals = new_brightness

                for idx in common:
                    px, py = hand_left_avg[idx]
                    grab_map_left[idx] = (back_project(px, py, grab_depth_left), px, py)
            else:
                is_grabbing_left = False

    elif is_grabbing_left:
        is_grabbing_left = False


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
