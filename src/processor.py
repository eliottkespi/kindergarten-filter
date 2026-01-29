#! /usr/bin/env python3

import face_recognition
import sys
import os
import json
import datetime
import argparse
import pickle
from sklearn import neighbors

# TODO: can we store training assets vectors instead of reprocessing every time ?
# TODO: use tabs in the whole project
# TODO: ensure using snake_case in python files and camelCase in javascript files
# TODO: add logger
# TODO: add comments
# TODO: add strategy explanation to the README.md
# TODO: add tests

IMAGE_EXTENSIONS = ('.jpg', '.png', '.jpeg')
VIDEO_EXTENSIONS = ('.mp4', '.mov', '.avi', '.mkv', '.3gp')

class JsonArgumentParser(argparse.ArgumentParser):
    """
    ArgumentParser that prints a JSON payload on errors.
    """

    def error(self, message):
        print(json.dumps({
            "found": False,
            "error": f"Argument error: {message}",
            "start_time": datetime.datetime.now().isoformat(),
            "params": None
        }))
        raise SystemExit(1)


def bounded_float_0_1(value):
    try:
        v = float(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"Invalid float: {value}") from e
    if not (0.0 <= v <= 1.0):
        raise argparse.ArgumentTypeError("Must be between 0.0 and 1.0")
    return v


def add_knn_args(parser):
    """
    Attach the KNN CLI args to an argparse parser or subparser.
    """
    parser.add_argument("--target-file", required=True, help="Path to the image/video file to process")
    parser.add_argument("--target-assets-path", required=True, help="Folder containing target person's photos (positive class)")
    parser.add_argument("--other-assets-path", required=True, help="Folder containing other people's photos (negative class)")
    parser.add_argument("--n-neighbors", type=int, default=3, help="Number of neighbors (k) for KNN (default: 3)")
    parser.add_argument("--tolerance", type=bounded_float_0_1, default=0.5, help="Distance tolerance for keeping neighbors (0.0-1.0, lower is stricter) (default: 0.5)")
    parser.add_argument("--hog-up-tolerance", type=bounded_float_0_1, default=None, help="Stricter tolerance for HOG upsample phase (0.0-1.0, default: tolerance-0.1)")
    parser.add_argument("--save-training-data", help="Path to save the trained model/data to a file")
    parser.add_argument("--load-training-data", help="Path to load the trained model/data from a file")


def add_threshold_args(parser):
    """
    Attach the Threshold CLI args to an argparse parser or subparser.
    """
    parser.add_argument("--target-file", required=True, help="Path to the image/video file to process")
    parser.add_argument("--target-assets-path", required=True, help="Folder containing only target reference images")
    parser.add_argument("--tolerance", type=bounded_float_0_1, default=0.6, help="Tolerance used by face_recognition.compare_faces() (0.0-1.0, lower is stricter) (default: 0.6)")


def build_arg_parser(prog, methods, description):
    """
    Build an argparse parser for this module.

    - methods can be ("knn",) to expose only KNN (used by debug_faces.py)
    - methods can be ("knn", "threshold") for the full processor CLI
    """
    parser = JsonArgumentParser(prog=prog, add_help=True, description=description)
    subparsers = parser.add_subparsers(dest="method", required=True)

    if "knn" in methods:
        knn = subparsers.add_parser("knn", help="KNN classifier (recommended for group photos)")
        add_knn_args(knn)

    if "threshold" in methods:
        thr = subparsers.add_parser("threshold", help="Direct distance threshold (simpler, no negative class needed)")
        add_threshold_args(thr)

    return parser


def parse_args(argv, prog, methods, description):
    parser = build_arg_parser(prog, methods, description)
    args = parser.parse_args(argv)

    if getattr(args, "method", None) == "knn" and getattr(args, "hog_up_tolerance", None) is None:
        args.hog_up_tolerance = max(0.0, args.tolerance - 0.1)

    return args


def load_hog_encodings(image):
    """
    Attempts to load a face encoding from an image file using HOG.
    """
    try:
        locations = face_recognition.face_locations(image, number_of_times_to_upsample=1, model="hog")
        if locations:
            return face_recognition.face_encodings(image, known_face_locations=locations)
    except Exception:
        return

def load_hog_encodings_with_upsample(image):
    """
    Attempts to load a face encoding from an image file using HOG with upsampling.
    """
    try:
        locations = face_recognition.face_locations(image, number_of_times_to_upsample=2, model="hog")
        if locations:
            return face_recognition.face_encodings(image, known_face_locations=locations)
    except Exception:
        return

def load_cnn_encodings(image):
    """
    Attempts to load a face encoding from an image file using CNN.
    """
    try:
        locations = face_recognition.face_locations(image, number_of_times_to_upsample=1, model="cnn")
        if locations:
            return face_recognition.face_encodings(image, known_face_locations=locations)
    except Exception:
        return

def try_load_face_encoding(path):
    """
    Attempts to load a face encoding from an image file.
    Tries standard HOG, then HOG with upsampling, then CNN.
    """
    try:
        image = face_recognition.load_image_file(path)

        for encoding_fn in [load_hog_encodings, load_hog_encodings_with_upsample, load_cnn_encodings]:
            encodings = encoding_fn(image)
            if encodings is not None:
                return encodings[0]

    except Exception:
        return

def collect_encodings(assets_path, label=""):
    """
    Collects face encodings from all images in the given assets path and returns them as a list of encodings and a list of labels.
    """
    X = []
    y = []
    paths = []

    if os.path.exists(assets_path):
        for img in os.listdir(assets_path):
            if img.lower().endswith(IMAGE_EXTENSIONS):
                full_path = os.path.join(assets_path, img)
                encoding = try_load_face_encoding(full_path)
                if encoding is not None:
                    X.append(encoding)
                    y.append(label)
                    paths.append(full_path)

    return X, y, paths


def load_knn_model(load_path):
    """
    Loads a KNN classifier from the given path.
    Returns (knn_clf, filenames, y) or None if loading fails.
    """
    if not load_path or not os.path.exists(load_path):
        return None

    try:
        with open(load_path, 'rb') as f:
            data = pickle.load(f)
            # Verify structure
            if isinstance(data, dict) and data.get("method") == "knn":
                 return data["data"], data["filenames"], data["labels"]
    except Exception as e:
         # Just warn and continue to train
         sys.stderr.write(f"Warning: Failed to load training data from {load_path}: {e}\n")
    return None

def save_knn_model(save_path, knn_clf, filenames, y):
    """
    Saves a KNN classifier to the given path.
    """
    if not save_path:
        return

    try:
        data = {
            "method": "knn",
            "data": knn_clf,
            "filenames": filenames,
            "labels": y,
            "timestamp": datetime.datetime.now().isoformat()
        }
        with open(save_path, 'wb') as f:
            pickle.dump(data, f)
    except Exception as e:
        sys.stderr.write(f"Warning: Failed to save training data to {save_path}: {e}\n")

def train_knn(target_assets_path, other_assets_path, n_neighbors, load_path=None, save_path=None):
    """
    Trains a KNN classifier using the given target and other assets paths.
    """
    # Try to load first (decache) - ONLY if save_path is NOT provided
    # If both are provided, we ignore load_path and force retraining + saving
    loaded_data = None
    if not save_path:
        loaded_data = load_knn_model(load_path)

    if loaded_data:
        return loaded_data

    # If loading failed or not requested (or skipped due to save_path), proceed with training
    X = []
    y = []
    filenames = []

    entity_to_path = {
        "target": target_assets_path,
        "other": other_assets_path
    }

    for entity, path in entity_to_path.items():
        X_entity, y_entity, paths_entity = collect_encodings(path, entity)
        if not X_entity or not y_entity:
            raise ValueError(f"No {entity} encodings found")

        X.extend(X_entity)
        y.extend(y_entity)
        filenames.extend(paths_entity)

    knn_clf = neighbors.KNeighborsClassifier(n_neighbors=int(n_neighbors), weights="distance")
    knn_clf.fit(X, y)

    # Save if requested (encache) - strictly after training
    # Note: we don't save if we just loaded successfully, as that would be redundant
    save_knn_model(save_path, knn_clf, filenames, y)

    return knn_clf, filenames, y

def filter_neighbors_within_tolerance(dists, idxs, tolerance):
    """
    Filters neighbors that are within the given tolerance.
    """
    valid_neighbors = []
    for i, dist in enumerate(dists[0]):
        if dist <= tolerance:
            idx = idxs[0][i]
            valid_neighbors.append((dist, idx))
    return valid_neighbors

def vote(model, valid_neighbors):
    """
    Votes using the given valid neighbors and returns a tuple of (is_target, target_votes, other_votes, vote_details).
    """
    target_votes = 0
    other_votes = 0
    details = []

    for dist, idx in valid_neighbors:
        # Get label
        class_idx = model._y[idx]
        label = model.classes_[class_idx]

        # Calculate weight (inverse distance)
        weight = 1.0 / (dist + 1e-6)

        if label == "target":
            target_votes += weight
        else:
            other_votes += weight

        details.append({
            'label': label,
            'weight': weight,
            'distance': dist,
            'index': idx
        })

    is_target = target_votes > other_votes
    return is_target, target_votes, other_votes, details

def check_knn(encoding, model, tolerance):
    """
    Checks if the given encoding is a target using the given KNN model and tolerance.
    """
    # Get K nearest neighbors (K is defined in model.n_neighbors)
    dists, idxs = model.kneighbors([encoding])

    # dists/idxs are numpy arrays; never use truthiness checks on them.
    if dists is None or idxs is None:
        return False
    if len(dists) == 0 or len(idxs) == 0:
        return False

    valid_neighbors = filter_neighbors_within_tolerance(dists, idxs, tolerance)
    if not valid_neighbors:
        return False

    is_target, _, _, _ = vote(model, valid_neighbors)
    return is_target


def check_threshold(encoding, known_encodings, tolerance):
    """
    Checks if the given encoding is a target using the given list of reference encodings and tolerance.
    """
    results = face_recognition.compare_faces(known_encodings, encoding, tolerance=tolerance)
    return any(results)

def initialize_results(args):
    return {
        "found": False,
        "params": vars(args),
        "detection_models": [],
        "start_time": datetime.datetime.now(),
        "duration_seconds": 0.0,
        "error": None
    }

def determine_is_photo(file_path):
    """
    Determines if the given file is a photo by extension.
    """
    ext = os.path.splitext(file_path)[1].lower()
    return ext in IMAGE_EXTENSIONS

def determine_is_video(file_path):
    """
    Determines if the given file is a video by extension.
    """
    ext = os.path.splitext(file_path)[1].lower()
    return ext in VIDEO_EXTENSIONS

def is_target_in_photo(prepared_data, args):
    """
    Checks if the target is in the photo using the given KNN model and arguments.
    """
    detection_models = []
    image = face_recognition.load_image_file(args.target_file)
    check_fn = check_knn if args.method == "knn" else check_threshold
    encoding_name_to_params = {
        "hog": {"load_encodings_fn": load_hog_encodings, "tolerance": args.tolerance},
        "hog_upsample": {"load_encodings_fn": load_hog_encodings_with_upsample, "tolerance": args.hog_up_tolerance},
        "cnn": {"load_encodings_fn": load_cnn_encodings, "tolerance": args.tolerance}
    }

    for encoding_name, params in encoding_name_to_params.items():
        detection_model = { "name": encoding_name, "faces_detected": 0, "found": False }
        detection_models.append(detection_model)
        encodings = params["load_encodings_fn"](image)
        if encodings is not None:
            detection_model["faces_detected"] = len(encodings)
            for encoding in encodings:
                if check_fn(encoding, prepared_data, params["tolerance"]):
                    detection_model["found"] = True
                    return { "found": True, "detection_models": detection_models }

    return { "found": False, "detection_models": detection_models }

def prepare_data(args):
    """
    Prepares the data for the given arguments. Returns an error if the data preparation fails, otherwise returns the prepared data.
    The prepared data may be a model for KNN or a list of reference encodings for threshold.
    """
    error = None
    prepared_data = None

    if args.method == "knn":
        try:
            prepared_data, _, _ = train_knn(
                target_assets_path=args.target_assets_path,
                other_assets_path=args.other_assets_path,
                n_neighbors=args.n_neighbors,
                load_path=getattr(args, 'load_training_data', None),
                save_path=getattr(args, 'save_training_data', None)
            )
            if not prepared_data:
                error = "Failed to train KNN model"
        except Exception as e:
            error = f"Training error: {str(e)}"

    elif args.method == "threshold":
        try:
            prepared_data = collect_encodings(args.target_assets_path)
            if not prepared_data:
                error = "No reference images found"
        except Exception as e:
            error = f"Loading reference images error: {str(e)}"

    else:
        error = "Invalid method for prepare_data"

    return error, prepared_data

def process_media(args):
    results = initialize_results(args)

    def on_completion():
        results["duration_seconds"] = (datetime.datetime.now() - results["start_time"]).total_seconds()
        results["start_time"] = results["start_time"].isoformat()
        return results

    def on_error(error):
        results["error"] = error
        return on_completion()

    is_photo = determine_is_photo(args.target_file)
    is_video = determine_is_video(args.target_file)
    if not is_photo and not is_video:
        return on_error(f"Invalid target file type: {os.path.splitext(args.target_file)[1].lower()}. Must be a photo or video with one of the following extensions: {IMAGE_EXTENSIONS} {VIDEO_EXTENSIONS}")

    error, prepared_data = prepare_data(args)
    if error:
        return on_error(error)

    if is_photo:
        result = is_target_in_photo(prepared_data, args)
        results.update(result)
        return on_completion()

    # TODO: implement video processing
    return on_error("Video processing not implemented")



    #     # VIDEO MODE - NOT TESTED!
    #     result_data["detection_model"] = "video_sampling"
    #     try:
    #         cap = cv2.VideoCapture(target_file)
    #         fps = cap.get(cv2.CAP_PROP_FPS) or 30
    #         frame_interval = int(fps)
    #         count = 0

    #         while cap.isOpened():
    #             ret, frame = cap.read()
    #             if not ret: break

    #             if count % frame_interval == 0:
    #                 rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    #                 locs = face_recognition.face_locations(rgb, number_of_times_to_upsample=1)
    #                 encs = face_recognition.face_encodings(rgb, locs)

    #                 for enc in encs:
    #                     if method == 'knn':
    #                         if check_knn(enc, model, tolerance=knn_tolerance): result_data["found"] = True
    #                     else:
    #                         if check_threshold(enc, references, threshold_tolerance): result_data["found"] = True

    #                     if result_data["found"]: break

    #             if result_data["found"]: break
    #             count += 1
    #         cap.release()
    #     except Exception as e:
    #          result_data["error"] = str(e)

    # # Calculate duration
    # end_time = datetime.datetime.now()
    # duration = (end_time - start_time).total_seconds()
    # result_data["duration_seconds"] = duration

    # return result_data


def main(argv):
    args = parse_args(argv, prog="processor.py", methods=("knn", "threshold"), description="Detect whether a target face appears in an image/video (KNN or threshold).")
    try:
        result = process_media(args)
        print(json.dumps(result))
    except Exception as e:
        # On crash, output false safe JSON so Node doesn't break
        print(json.dumps({
            "found": False,
            "error": str(e),
            "timestamp": datetime.datetime.now().isoformat()
        }))
        raise


if __name__ == "__main__":
    main(sys.argv[1:])