import numpy as np
import os
import cv2
from datetime import datetime

import numpy as np
import pandas as pd
from tabulate import tabulate
import os
from datetime import datetime


class ImageBuffer:
    def __init__(self, buffer_dir):
        self.buffer_dir = buffer_dir
        os.makedirs(self.buffer_dir, exist_ok=True)
        self.counter = 0

    def add_image(self, img):
        os.makedirs(self.buffer_dir, exist_ok=True)
        img = np.transpose(img, (1, 2, 0))  #  (C, H, W) → (H, W, C)
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        filepath = os.path.join(self.buffer_dir, f"frame_{self.counter:06d}.jpg")
        cv2.imwrite(filepath, img_bgr)
        self.counter += 1


class JointTrajectoryVisualizer:
    def __init__(self, save_dir, filename):
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        self.log_path = os.path.join(self.save_dir, filename)
        self.log1_path = os.path.join(self.save_dir, 'debug.log')

        # 列名：左臂 L0-L6，右臂 R0-R6
        self.columns = [f"L{i}" for i in range(7)] + [f"R{i}" for i in range(7)]
        self.prev_pred_last_step=None

    def visualize(self, current_joints, predicted_joints, step=0):
        os.makedirs(self.save_dir, exist_ok=True)

        current_joints = np.array(current_joints.cpu().numpy()).flatten()
        predicted_joints = np.array(predicted_joints)

        if self.prev_pred_last_step is not None:
            error = np.abs(self.prev_pred_last_step - current_joints)
            mean_error = np.mean(error)
            max_error = np.max(error)
            argmax_dim = np.argmax(error)

            with open(self.log1_path, "a") as f:
                f.write(f"\n[Step {step}] 时间: {datetime.now()}\n")
                f.write(f"Error (|Pred_last_prev - Obs_current|):\n")
                f.write(f"  Mean: {mean_error:.6f}, Max: {max_error:.6f} (dim {argmax_dim})\n")
                f.write("  Per-dim: " + "  ".join([f"{e:.6f}" for e in error]) + "\n")
        self.prev_pred_last_step = predicted_joints[-1].copy()

        data = []
        data.append(["Current"] + current_joints.tolist())
        for t in range(predicted_joints.shape[0]):
            action = predicted_joints[t]
            data.append([f"Pred_{t + 1:02d}"] + action.tolist())

        df = pd.DataFrame(data, columns=["Step"] + self.columns)
        table_str = tabulate(df, headers="keys", tablefmt="grid", floatfmt=".6f")

        print(f"\n🔍 Step {step} - 关节位置轨迹")
        print(table_str)

        with open(self.log_path, "a") as f:
            f.write(f"\n[Step {step}] 时间: {datetime.now()}\n")
            f.write(table_str)
            f.write("\n")


class SERVERLOG:
    def __init__(self, img_dirs, joint_dir, joint_file):
        self.img_buffers = []
        for img_dir in img_dirs:
            self.img_buffers.append(ImageBuffer(img_dir))
        self.joint_visualizer = JointTrajectoryVisualizer(joint_dir, joint_file)
        self.step = 0  # 记录当前步数

    def write(self, img_list, current_joints, predicted_joints):
        for i, img in enumerate(img_list):
            self.img_buffers[i].add_image(img)
        self.joint_visualizer.visualize(
            current_joints=current_joints,
            predicted_joints=predicted_joints,
            step=self.step
        )
        self.step += 1
