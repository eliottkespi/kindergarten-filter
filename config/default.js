require('dotenv').config();

module.exports = {
    // --- GENERAL SETTINGS ---
    SOURCE_GROUP_ID: process.env.SOURCE_GROUP_ID || '',
    TARGET_GROUP_ID: process.env.TARGET_GROUP_ID || '',
    TEMP_DIR: './tmp_media',
    PYTHON_SCRIPT_PATH: './src/processor.py',

    // --- AI ENGINE CONFIGURATION ---
    // Choose Method: 'knn' (Recommended, requires training) OR 'threshold' (Simpler)
    AI_METHOD: 'knn',

    // PATHS
    // For KNN: provide separate folders for the target person and "other" people
    TARGET_ASSETS_PATH_KNN: './assets/son',
    ASSETS_OTHER_PATH_KNN: './assets/other',
    // For Threshold: folder containing only photos of the target person
    TARGET_ASSETS_PATH_THRESHOLD: './assets/son',

    // TUNING
    // For KNN: Number of neighbors to compare (usually 3-5)
    KNN_NEIGHBORS: 3,
    // For KNN: Distance tolerance for keeping neighbors (lower is stricter)
    KNN_TOLERANCE: 0.5,
    // For KNN: Stricter tolerance for HOG upsample phase (optional).
    // If omitted/null, Python will default to max(0, KNN_TOLERANCE - 0.1).
    // KNN_HOG_UP_TOLERANCE: 0.4,
    // For Threshold: Lower is stricter (0.6 is default, 0.5 is strict)
    THRESHOLD_TOLERANCE: 0.55,

    // --- SAFETY (HUMAN BEHAVIOR) ---
    MIN_DELAY_MS: 2000,
    MAX_DELAY_MS: 5000
};
