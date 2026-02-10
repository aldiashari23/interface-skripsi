# config.py
import os
BASE_DIR = os.path.dirname(__file__)
FILES_DIRR = os.path.join(BASE_DIR, "files")
FILES_DIR = "files"

CONFIG = {
    "label_map_path": f"{FILES_DIR}/label_map.pkl",

    # Tokenizer per skenario
    "tokenizers": {
        "baseline": f"{FILES_DIR}/tokenizerbaseline.pkl",
        "overteks": f"{FILES_DIR}/tokenizeraug.pkl",
    },

    # FastText utk SMOTE (sequence-embedding)
    "fasttext": {
        "use_ft_runtime": True,                # set False kalau embedding sdh tertanam di model SMOTE
        "path": os.path.join(FILES_DIR, "fttrain_bahasadaerahnew.bin"),
        "embedding_dim": 200                   # ganti sesuai dim FastText kamu
    },

    # panjang sequence default
    "default_max_len": 100,

    # 3 skenario × 6 varian
    "models": {
        "baseline": {
            "v1": f"{FILES_DIR}/baseline/MB_01.h5",
            "v2": f"{FILES_DIR}/baseline/MB_02.h5",
            "v3": f"{FILES_DIR}/baseline/MB_03.h5",
            "v4": f"{FILES_DIR}/baseline/MB_04.h5",
            "v5": f"{FILES_DIR}/baseline/MB_05.h5",
            "v6": f"{FILES_DIR}/baseline/MB_06.h5",
        },
        "overteks": {
            "v1": f"{FILES_DIR}/overteks/MOT_01.h5",
            "v2": f"{FILES_DIR}/overteks/MOT_02.h5",
            "v3": f"{FILES_DIR}/overteks/MOT_03.h5",
            "v4": f"{FILES_DIR}/overteks/MOT_04.h5",
            "v5": f"{FILES_DIR}/overteks/MOT_05.h5",
            "v6": f"{FILES_DIR}/overteks/MOT_06.h5",
        },
        "smote": {
            "v1": f"{FILES_DIR}/smote/MS_01.h5",
            "v2": f"{FILES_DIR}/smote/MS_02.h5",
            "v3": f"{FILES_DIR}/smote/MS_03.h5",
            "v4": f"{FILES_DIR}/smote/MS_04.h5",
            "v5": f"{FILES_DIR}/smote/MS_05.h5",
            "v6": f"{FILES_DIR}/smote/MS_06.h5",
        }
    }
}
