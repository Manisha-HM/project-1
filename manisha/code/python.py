import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import pyttsx3
import matplotlib.pyplot as plt
import math
from scipy import spatial


def start_pose_detection():
    # Initialize the pyttsx3 engine
    engine = pyttsx3.init()
    # This function is used to convert the input message into speech using a text-to-speech engine.
    def speak_message(message):
        engine.say(message)
        engine.runAndWait()
    def start_pose_assistance():
        speak_message("Welcome to the virtual pose assistance system. Kindly position yourself in front of the camera.")

    mp_drawing = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose


    # Adjust angle to be within 0-180°
    def calculateAngle(a, b, c):
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
        
        angle = np.abs(radians * 180.0 / np.pi)

        if angle > 180.0:
            angle = 360 - angle

        return angle

    start_pose_assistance()
    def extractKeypoint(path):
        IMAGE_FILES = [path]
        stage = None
        joint_list_video = pd.DataFrame([])
        count = 0

        # Initialize default values for angles and keypoints
        angle1 = angle2 = angle3 = angle4 = angle5 = angle6 = angle7 = angle8 = 0
        keypoints = []  # Initialize keypoints as an empty list

        with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
            for idx, file in enumerate(IMAGE_FILES):
                image = cv2.imread(file)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                results = pose.process(image)

                image.flags.writeable = True
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                image_h, image_w, _ = image.shape

                try:
                    landmarks = results.pose_landmarks.landmark
                    print(landmarks)
                    # Define body parts
                    left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                                     landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]

                    left_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                                  landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]

                    left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                                  landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]

                    right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                                      landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]

                    right_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
                                   landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]

                    right_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                                   landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]

                    left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                                landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]

                    left_knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x,
                                 landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]

                    left_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                                  landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]

                    right_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                                 landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]

                    right_knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x,
                                  landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]

                    right_ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,
                                   landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]

                    # Calculate angles safely
                    angle1 = calculateAngle(right_shoulder, right_elbow, right_wrist)
                    angle2 = calculateAngle(left_shoulder, left_elbow, left_wrist)
                    angle3 = calculateAngle(right_elbow, right_shoulder, right_hip)
                    angle4 = calculateAngle(left_elbow, left_shoulder, left_hip)
                    angle5 = calculateAngle(right_shoulder, right_hip, right_knee)
                    angle6 = calculateAngle(left_shoulder, left_hip, left_knee)
                    angle7 = calculateAngle(right_hip, right_knee, right_ankle)
                    angle8 = calculateAngle(left_hip, left_knee, left_ankle)

                    # Populate keypoints with data
                    keypoints = []
                    for point in landmarks:
                        keypoints.append({
                            'X': point.x,
                            'Y': point.y,
                            'Z': point.z,
                        })

                except Exception as e:
                    print(f"Error calculating angles: {e}")
                    pass  # Handle any other errors gracefully

                # Create the keypoints display
                joint_list = pd.DataFrame([])

                for i, data_point in zip(range(len(landmarks)), landmarks):
                    joints = pd.DataFrame({
                        'frame': count,
                        'id': i,
                        'x': data_point.x,
                        'y': data_point.y,
                        'z': data_point.z,
                        'vis': data_point.visibility
                    }, index=[0])
#                    joint_list = joint_list.append(joints, ignore_index=True)

                joint_list_video = pd.concat([joint_list_video, joint_list], ignore_index=True)

                # Display angles and body parts
                cv2.putText(image, str(int(angle1)), (40, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0], 2, cv2.LINE_AA)
                cv2.putText(image, str(int(angle2)), (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0], 2, cv2.LINE_AA)
                cv2.putText(image, str(int(angle3)), (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0], 2, cv2.LINE_AA)
                cv2.putText(image, str(int(angle4)), (40, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0], 2, cv2.LINE_AA)
                cv2.putText(image, str(int(angle5)), (40, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0], 2, cv2.LINE_AA)
                cv2.putText(image, str(int(angle6)), (40, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0], 2, cv2.LINE_AA)
                cv2.putText(image, str(int(angle7)), (40, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0], 2, cv2.LINE_AA)
                cv2.putText(image, str(int(angle8)), (40, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0], 2, cv2.LINE_AA)

                # Render detections
                mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

                # Show the output
                if cv2.waitKey(0) & 0xFF == ord('q'):
                    break

            cv2.destroyAllWindows()
        return landmarks, keypoints, [angle1, angle2, angle3, angle4, angle5, angle6, angle7, angle8], image


    def detectPose(image, pose, display=True):
        output_image = image.copy()
        imageRGB = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = pose.process(imageRGB)
        height, width, _ = image.shape
        landmarks = []
        if results.pose_landmarks:

            mp_drawing.draw_landmarks(output_image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                      mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=5, circle_radius=2),
                                      mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=5, circle_radius=2)
                                      )
            for landmark in results.pose_landmarks.landmark:
                landmarks.append((int(landmark.x * width), int(landmark.y * height),
                                  (landmark.z * width)))
        if display:
            plt.figure(figsize=[22, 22])
            plt.subplot(121);
            plt.imshow(image[:, :, ::-1]);
            plt.title("Original Image");
            plt.axis('off');
            plt.subplot(122);
            plt.imshow(output_image[:, :, ::-1]);
            plt.title("Output Image");
            plt.axis('off');

            mp_drawing.plot_landmarks(results.pose_world_landmarks, mp_pose.POSE_CONNECTIONS)

        else:
            return output_image, landmarks


    def compare_pose(image, angle_point, angle_user, angle_target):
        angle_user = np.array(angle_user)
        angle_target = np.array(angle_target)
        angle_point = np.array(angle_point)
        stage = 0
        cv2.rectangle(image, (0, 0), (370, 40), (255, 255, 255), -1)
        cv2.rectangle(image, (0, 40), (370, 370), (255, 255, 255), -1)
        cv2.putText(image, str("Score:"), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0], 2, cv2.LINE_AA)
        height, width, _ = image.shape

        if angle_user[0] < (angle_target[0] - 15):
            # print("Extend the right arm at elbow")
            stage = stage + 1
            cv2.putText(image, str("Extend the right arm at elbow"), (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0],
                        2, cv2.LINE_AA)
            cv2.circle(image, (int(angle_point[0][0] * width), int(angle_point[0][1] * height)), 30, (0, 0, 255), 5)


        if angle_user[0] > (angle_target[0] + 15):
            # print("Fold the right arm at elbow")
            stage = stage + 1
            cv2.putText(image, str("Fold the right arm at elbow"), (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0], 2,
                        cv2.LINE_AA)
            cv2.circle(image, (int(angle_point[0][0] * width), int(angle_point[0][1] * height)), 30, (0, 0, 255), 5)

        if angle_user[1] < (angle_target[1] - 15):
            # print("Extend the left arm at elbow")
            stage = stage + 1
            cv2.putText(image, str("Extend the left arm at elbow"), (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0],
                        2, cv2.LINE_AA)
            cv2.circle(image, (int(angle_point[1][0] * width), int(angle_point[1][1] * height)), 30, (0, 0, 255), 5)

        if angle_user[1] > (angle_target[1] + 15):
            # print("Fold the left arm at elbow")
            stage = stage + 1
            cv2.putText(image, str("Fold the left arm at elbow"), (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0], 2,
                        cv2.LINE_AA)
            cv2.circle(image, (int(angle_point[1][0] * width), int(angle_point[1][1] * height)), 30, (0, 0, 255), 5)

        if angle_user[2] < (angle_target[2] - 15):
            # print("Lift your right arm")
            stage = stage + 1
            cv2.putText(image, str("Lift your right arm"), (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0], 2,
                        cv2.LINE_AA)
            cv2.circle(image, (int(angle_point[2][0] * width), int(angle_point[2][1] * height)), 30, (0, 0, 255), 5)

        if angle_user[2] > (angle_target[2] + 15):
            # print("Put your arm down a little")
            stage = stage + 1
            cv2.putText(image, str("Put your arm down a little"), (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0], 2,
                        cv2.LINE_AA)
            cv2.circle(image, (int(angle_point[2][0] * width), int(angle_point[2][1] * height)), 30, (0, 0, 255), 5)

        if angle_user[3] < (angle_target[3] - 15):
            # print("Lift your left arm")
            stage = stage + 1
            cv2.putText(image, str("Lift your left arm"), (10, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0], 2,
                        cv2.LINE_AA)
            cv2.circle(image, (int(angle_point[3][0] * width), int(angle_point[3][1] * height)), 30, (0, 0, 255), 5)

        if angle_user[3] > (angle_target[3] + 15):
            # print("Put your arm down a little")
            stage = stage + 1
            cv2.putText(image, str("Put your arm down a little"), (10, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0], 2,
                        cv2.LINE_AA)
            cv2.circle(image, (int(angle_point[3][0] * width), int(angle_point[3][1] * height)), 30, (0, 0, 255), 5)

        if angle_user[4] < (angle_target[4] - 15):
            # print("Extend the angle at right hip")
            stage = stage + 1
            cv2.putText(image, str("Extend the angle at right hip"), (10, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0],
                        2, cv2.LINE_AA)
            cv2.circle(image, (int(angle_point[4][0] * width), int(angle_point[4][1] * height)), 30, (0, 0, 255), 5)

        if angle_user[4] > (angle_target[4] + 15):
            # print("Reduce the angle at right hip")
            stage = stage + 1
            cv2.putText(image, str("Reduce the angle of at right hip"), (10, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        [0, 153, 0], 2, cv2.LINE_AA)
            cv2.circle(image, (int(angle_point[4][0] * width), int(angle_point[4][1] * height)), 30, (0, 0, 255), 5)

        if angle_user[5] < (angle_target[5] - 15):
            # print("Extend the angle at left hip")
            stage = stage + 1
            cv2.putText(image, str("Extend the angle at left hip"), (10, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0],
                        2, cv2.LINE_AA)
            cv2.circle(image, (int(angle_point[5][0] * width), int(angle_point[5][1] * height)), 30, (0, 0, 255), 5)

        if angle_user[5] > (angle_target[5] + 15):
            # print("Reduce the angle at left hip")
            stage = stage + 1
            cv2.putText(image, str("Reduce the angle at left hip"), (10, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0],
                        2, cv2.LINE_AA)
            cv2.circle(image, (int(angle_point[5][0] * width), int(angle_point[5][1] * height)), 30, (0, 0, 255), 5)

        if angle_user[6] < (angle_target[6] - 15):
            # print("Extend the angle of right knee")
            stage = stage + 1
            cv2.putText(image, str("Extend the angle of right knee"), (10, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0],
                        2, cv2.LINE_AA)
            cv2.circle(image, (int(angle_point[6][0] * width), int(angle_point[6][1] * height)), 30, (0, 0, 255), 5)

        if angle_user[6] > (angle_target[6] + 15):
            # print("Reduce the angle of right knee")
            stage = stage + 1
            cv2.putText(image, str("Reduce the angle at right knee"), (10, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0],
                        2, cv2.LINE_AA)
            cv2.circle(image, (int(angle_point[6][0] * width), int(angle_point[6][1] * height)), 30, (0, 0, 255), 5)

        if angle_user[7] < (angle_target[7] - 15):
            # print("Extend the angle at left knee")
            stage = stage + 1
            cv2.putText(image, str("Extend the angle at left knee"), (10, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0],
                        2, cv2.LINE_AA)
            cv2.circle(image, (int(angle_point[7][0] * width), int(angle_point[7][1] * height)), 30, (0, 0, 255), 5)

        if angle_user[7] > (angle_target[7] + 15):
            # print("Reduce the angle at left knee")
            stage = stage + 1
            cv2.putText(image, str("Reduce the angle at left knee"), (10, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [0, 153, 0],
                        2, cv2.LINE_AA)
            cv2.circle(image, (int(angle_point[7][0] * width), int(angle_point[7][1] * height)), 30, (0, 0, 255), 5)

        if stage != 0:
            # Calculate the score
            score = 100 - (stage * 10)  # Example score logic: Deduct 10 points for each correction

            if score >= 85:
                # Pose is recognized as perfect if score >= 85
                cv2.putText(image, str("PERFECT!"),
                            (150, 25), cv2.FONT_HERSHEY_SIMPLEX, 1, [0, 255, 0], 2, cv2.LINE_AA)

            else:
                # Pose needs improvement if score < 85
                cv2.putText(image, str("NOT PERFECT"),
                            (150, 25), cv2.FONT_HERSHEY_SIMPLEX, 1, [0, 0, 255], 2, cv2.LINE_AA)
                cv2.putText(image, str("You need to improve your pose!"),
                            (100, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, [0, 0, 255], 1, cv2.LINE_AA)
        else:
            # Pose is already perfect (stage = 0)
            cv2.putText(image, str("PERFECT, Great pose! Keep it up!"),
                        (150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, [0, 255, 0], 2, cv2.LINE_AA)


    def Average(lst):
        return sum(lst) / len(lst)


    def dif_compare(x, y):
        average = []
        for i, j in zip(range(len(list(x))), range(len(list(y)))):
            result = 1 - spatial.distance.cosine(list(x[i].values()), list(y[j].values()))
            average.append(result)
        score = math.sqrt(2 * (1 - round(Average(average), 2)))
        #print(Average(average))
        return score


    def diff_compare_angle(x, y):
        new_x = []
        for i, j in zip(range(len(x)), range(len(y))):
            z = np.abs(x[i] - y[j]) / ((x[i] + y[j]) / 2)
            new_x.append(z)
             #print(new_x[i])
        return Average(new_x)


    def convert_data(landmarks):
        df = pd.DataFrame(columns=['x', 'y', 'z', 'vis'])
        for i in range(len(landmarks)):
            df = df.append({"x": landmarks[i].x,
                            "y": landmarks[i].y,
                            "z": landmarks[i].z,
                            "vis": landmarks[i].visibility
                            }, ignore_index=True)
        return df


    cap = cv2.VideoCapture(0)
    print("post detection started")
    path = "static/images/yoga25.jpg"
    x = extractKeypoint(path)
    dim = (960, 760)
    resized = cv2.resize(x[3], dim, interpolation=cv2.INTER_AREA)
    cv2.imshow('target', resized)
    angle_target = x[2]
    point_target = x[1]

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = pose.process(image)

            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            image_height, image_width, _ = image.shape
            image = cv2.resize(image, (int(image_width * (860 / image_height)), 860))

            try:
                landmarks = results.pose_landmarks.landmark

                shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                            landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y,
                            landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].z,
                            round(landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].visibility * 100, 2)]
                elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                         landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y,
                         landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].z,
                         round(landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].visibility * 100, 2)]
                wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                         landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y,
                         landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].z,
                         round(landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].v)]