import os
import numpy as np
from preprocessing import extract_window_features

def load_dataset(root_dir):
    X, y, trials, subjects = [], [], [], []
    trial_id = 0

    for session in os.listdir(root_dir):
        session_path = os.path.join(root_dir, session)
        if not os.path.isdir(session_path):
            continue

        for subject in os.listdir(session_path):
            subject_path = os.path.join(session_path, subject)
            subject_id = int(subject.split("_")[-1])

            for file in os.listdir(subject_path):
                if not file.endswith(".csv"):
                    continue

                label = int(file.split("_")[0].replace("gesture", ""))
                feats = extract_window_features(os.path.join(subject_path, file))

                for f in feats:
                    X.append(f)
                    y.append(label)
                    trials.append(trial_id)
                    subjects.append(subject_id)

                trial_id += 1

    return map(np.array, (X, y, trials, subjects))
