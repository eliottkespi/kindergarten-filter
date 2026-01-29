import os
import sys
import datetime
from pathlib import Path

import cv2
import face_recognition

# Allow importing ../src/processor.py as a module named "processor"
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
sys.path.insert(0, str(_SRC_DIR))

import processor


# --------------------------
# Pretty terminal output (ANSI)
# --------------------------
_NO_COLOR = os.environ.get("NO_COLOR") is not None or os.environ.get("TERM") == "dumb"
_USE_COLOR = (not _NO_COLOR) and hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def _s(text: str, *codes: str) -> str:
    if not _USE_COLOR or not codes:
        return text
    return f"\033[{';'.join(codes)}m{text}\033[0m"

def bold(text: str) -> str:
    return _s(text, "1")

def underline(text: str) -> str:
    return _s(text, "4")

def dim(text: str) -> str:
    return _s(text, "2")

def red(text: str) -> str:
    return _s(text, "31")

def green(text: str) -> str:
    return _s(text, "32")

def yellow(text: str) -> str:
    return _s(text, "33")

def cyan(text: str) -> str:
    return _s(text, "36")

def gray(text: str) -> str:
    return _s(text, "90")

def save_debug_face(image_rgb, location, phase, face_idx):
    """
    Save cropped face to /tmp for inspection.
    """
    top, right, bottom, left = location
    height, width, _ = image_rgb.shape

    margin = 20
    top = max(0, top - margin)
    bottom = min(height, bottom + margin)
    left = max(0, left - margin)
    right = min(width, right + margin)

    face_image = image_rgb[top:bottom, left:right]
    face_bgr = cv2.cvtColor(face_image, cv2.COLOR_RGB2BGR)

    timestamp = datetime.datetime.now().strftime("%H%M%S")
    filename = f"/tmp/debug_face_{phase}_{face_idx}_{timestamp}.jpg"
    cv2.imwrite(filename, face_bgr)
    return filename

def describe_neighbors(knn_clf, filenames, labels, enc, tolerance, n_neighbors):
    distances, indices = knn_clf.kneighbors([enc], n_neighbors=n_neighbors)

    # Use processor logic to filter
    valid_neighbors = processor.filter_neighbors_within_tolerance(distances, indices, tolerance)
    valid_indices = {idx for _, idx in valid_neighbors}

    print(bold(f"  Neighbors (top {n_neighbors}):"))
    for dist, idx in zip(distances[0], indices[0]):
        fname = filenames[idx]
        label = labels[idx]

        kept = idx in valid_indices
        status = green("KEPT") if kept else red("DROPPED (>tol)")
        dist_str = green(f"{dist:.4f}") if kept else red(f"{dist:.4f}")

        print(f"    - {fname} ({label}): distance {dist_str}  {status}")

    if not valid_neighbors:
        print(f"  {red(bold('Decision: unknown'))} {dim(f'[no neighbors within {tolerance}]')}")
        return "unknown"

    # Use processor logic to vote
    is_target, target_votes, other_votes, details = processor.vote(knn_clf, valid_neighbors)

    print(bold("  Voting with kept neighbors:"))
    for detail in details:
        label = detail['label']
        weight = detail['weight']

        if label == "target":
            label_str = green("target")
        else:
            label_str = yellow("other")

        print(f"    - {label_str}: weight {weight:.2f}")

    prediction = "target" if is_target else "other"
    pred_str = green("target") if prediction == "target" else yellow("other")
    print(f"  {green(bold('Decision:'))} {bold(pred_str)}")
    print(f"  {bold('Score:')} Target={green(f'{target_votes:.2f}')} vs Other={yellow(f'{other_votes:.2f}')}")
    return prediction


def phase_locs_and_encs(image_rgb, phase):
    """
    Return (locs, encs) for a phase. We compute locs here so we can crop faces.
    """
    if phase == "hog":
        locs = face_recognition.face_locations(image_rgb, number_of_times_to_upsample=1, model="hog")
    elif phase == "hog_upsample":
        locs = face_recognition.face_locations(image_rgb, number_of_times_to_upsample=2, model="hog")
    elif phase == "cnn":
        locs = face_recognition.face_locations(image_rgb, number_of_times_to_upsample=1, model="cnn")
    else:
        raise ValueError(f"Unknown phase: {phase}")

    encs = face_recognition.face_encodings(image_rgb, known_face_locations=locs) if locs else []
    return locs, encs


def run_debug(args):
    print(bold(cyan(f"--- Debugging {args.target_file} ---")))
    print(gray("Loading training assets..."))

    try:
        knn_clf, filenames, labels = processor.train_knn(
            args.target_assets_path,
            args.other_assets_path,
            args.n_neighbors,
            load_path=getattr(args, 'load_training_data', None),
            save_path=getattr(args, 'save_training_data', None)
        )
    except Exception as e:
        print(red(f"Failed to train KNN model: {e}"))
        return 2

    print(gray(f"Loaded {len(labels)} training faces ({labels.count('target')} target, {labels.count('other')} other)."))
    print(gray(f"Processing target: {args.target_file}"))
    image = face_recognition.load_image_file(args.target_file)

    # Phase 1: HOG
    print("\n" + bold(underline(cyan("--- PHASE 1: HOG (upsample=1) ---"))))
    locs, encs = phase_locs_and_encs(image, "hog")
    print(gray(f"Found {len(locs)} faces."))

    for i, (enc, loc) in enumerate(zip(encs, locs), start=1):
        saved_path = save_debug_face(image, loc, "p1_hog", i)
        print(f"\n{bold('Face')} {bold(str(i))} {dim(f'(saved to {saved_path})')}")
        decision = describe_neighbors(knn_clf, filenames, labels, enc, tolerance=args.tolerance, n_neighbors=args.n_neighbors)
        if decision == "target":
            print(dim("  (Processor would stop here: found in Phase 1.)"))
            return 0

    # Phase 2: HOG Upsample
    print("\n" + bold(underline(cyan("--- PHASE 2: HOG (upsample=2) ---"))))
    print(gray(f"Using stricter phase-2 tolerance: {args.hog_up_tolerance}"))
    locs, encs = phase_locs_and_encs(image, "hog_upsample")
    print(gray(f"Found {len(locs)} faces."))

    for i, (enc, loc) in enumerate(zip(encs, locs), start=1):
        saved_path = save_debug_face(image, loc, "p2_hog_up", i)
        print(f"\n{bold('Face')} {bold(str(i))} {dim(f'(saved to {saved_path})')}")
        decision = describe_neighbors(knn_clf, filenames, labels, enc, tolerance=args.hog_up_tolerance, n_neighbors=args.n_neighbors)
        if decision == "target":
            print(dim("  (Processor would stop here: found in Phase 2.)"))
            return 0

    # Phase 3: CNN
    print("\n" + bold(underline(cyan("--- PHASE 3: CNN ---"))))
    locs, encs = phase_locs_and_encs(image, "cnn")
    print(gray(f"Found {len(locs)} faces."))

    for i, (enc, loc) in enumerate(zip(encs, locs), start=1):
        saved_path = save_debug_face(image, loc, "p3_cnn", i)
        print(f"\n{bold('Face')} {bold(str(i))} {dim(f'(saved to {saved_path})')}")
        _ = describe_neighbors(knn_clf, filenames, labels, enc, tolerance=args.tolerance, n_neighbors=args.n_neighbors)

    return 0


def main(argv):
    args = processor.parse_args(argv, prog="debug_faces.py", methods=("knn",), description="Debug KNN face matching for a single target file.")
    return run_debug(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
