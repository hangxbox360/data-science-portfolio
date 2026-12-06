# Archive: original notebooks

The earlier notebooks behind the projects in this repository, kept as they were written (outputs cleared,
private links removed). They show where the cleaned-up projects started. Videos, images and trained weights
are not included.

| Notebook | Year | What it does | Became |
|:--|:--:|:--|:--|
| [2022_mediapipe_holistic_keypoints](2022_mediapipe_holistic_keypoints.ipynb) | 2022 | Runs MediaPipe Holistic on video and extracts body, face and hand keypoints (1,662 values per frame); tested on assault clips | [05](../05_pose_action_recognition.ipynb) |
| [2022_mediapipe_pose_3d](2022_mediapipe_pose_3d.ipynb) | 2022 | Draws Holistic face, body and hand landmarks on video, and plots MediaPipe Pose 3D world landmarks (x, y, z in metres) | [05](../05_pose_action_recognition.ipynb) |
| [2022_pose_features_action_classifier](2022_pose_features_action_classifier.ipynb) | 2022 | Reduces the keypoints to 12 body joints, builds slope / sigmoid / distance features and trains Conv1D + GRU + LSTM models (TensorFlow) on 7 actions | [05](../05_pose_action_recognition.ipynb) |
| [2022_action_detection_refined_from_tutorial](2022_action_detection_refined_from_tutorial.ipynb) | 2022 | My extension of a sign-language action-detection tutorial (MediaPipe Holistic + LSTM) | [05](../05_pose_action_recognition.ipynb) |
| [2020_yolov4_custom_darknet_colab](2020_yolov4_custom_darknet_colab.ipynb) | 2020 | Training a custom YOLOv4 detector with darknet on Google Colab (GPU) on my own labelled images; best mAP@0.5 = 56.1% | – |

## Credits

* `2022_action_detection_refined_from_tutorial` builds on Nicholas Renotte's *Action Detection for Sign
  Language* tutorial (MediaPipe Holistic + LSTM).
* `2020_yolov4_custom_darknet_colab` follows a public Colab tutorial for custom training with
  [AlexeyAB/darknet](https://github.com/AlexeyAB/darknet). The training images are photos of people and
  are not published.
