"""Project-wide constants. Do not change without recording the change in CHANGELOG.md."""
MODALITIES = ["t1", "t1ce", "t2", "flair"]          # channel order of E1 NPZ `image`
COMPONENTS = MODALITIES + ["seg"]
NATIVE_LABELS = (0, 1, 2, 4)
LABEL_TO_CONTIGUOUS = {0: 0, 1: 1, 2: 2, 4: 3}
CONTIGUOUS_TO_LABEL = {v: k for k, v in LABEL_TO_CONTIGUOUS.items()}
# Regions in CONTIGUOUS label space.  ET subset TC subset WT.
REGIONS = {"ET": (3,), "TC": (1, 3), "WT": (1, 2, 3)}
N_CLASSES = 4
N_MODALITIES = 4

# Locked patient split (E0, seed 42).  SHA-256 of split.csv bytes, copied from the E0 notebook output.
# NOTE: the master prompt quoted a 63-character string (missing the trailing 'e'); the E0 notebook output has 64 characters.
SPLIT_SEED = 42
SPLIT_SHA256 = "7c90939dc1495685ed8d84dc35f6cbfb75205fabcce8465750b28dfc98d9b75e"
SPLIT_COUNTS = {"train": 1000, "val": 125, "test": 126}
N_PATIENTS = 1251
SPLIT_COLUMNS = ["case_id", "split", "has_et", "vox_et", "vox_wt"]

# Design-document defaults (Thiet_ke_thi_nghiem_Phan_doan_u_nao_3D_14.12.2026)
SEEDS_MAIN = (11, 23, 47, 71, 89)
SEEDS_SCREEN = (11,)
SEEDS_CONFIRM = (11, 23, 47)
LR = 2e-4
WEIGHT_DECAY = 1e-5
MAX_STEPS = 40_000
PILOT_STEPS = 10_000
VAL_EVERY = 1_000
SW_OVERLAP = 0.5
P_TUMOR_CENTERED = 0.5
NSD_TOLERANCES_MM = (1.0, 2.0)
TIE_MARGIN_MDSC = 0.002
# Fixed FOV diagonal (mm) used as HD95 penalty when exactly one of pred/GT is empty (BraTS 240x240x155 @1mm)
HD95_PENALTY_MM = float((240**2 + 240**2 + 155**2) ** 0.5)
