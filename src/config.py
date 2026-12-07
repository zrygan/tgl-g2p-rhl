from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "tgl-g2p.csv"
OUT = ROOT / ".out"

TWO_STAGE_DIR = "byt5_two_stage_15ep"
ONLINE_DIR = "byt5"
SPELLING_DIR = "spelling"

MODEL_WEIGHTS_FILE = "model.pt"
RUN_JSON = "run.json"
COMPARE_JSON = "compare.json"
IL_NPY = "il.npy"
IL_JSON = "il.json"
RL_NPY = "rl.npy"
TEST_PREDS_TSV = "test_preds.tsv"
LABELS_TSV = "labels.tsv"

SEED = 42
BATCH_SIZE = 64
TOP_FRAC = 0.2
BYT5_MODEL = "google/byt5-small"

TWO_STAGE_SETTINGS = dict(
    model=BYT5_MODEL,
    batch=32,
    lr=3e-4,
    epochs=15,
    top=TOP_FRAC,
    stage2_lr=1e-4,
    stage2_steps=700,
    stage2_eval_every=70,
)

ONLINE_SETTINGS = dict(
    model=BYT5_MODEL,
    pool=256,
    batch=64,
    steps=2000,
    eval_every=250,
    il_steps=1000,
    il_eval_every=100,
    lr=3e-4,
    warmup=0.05,
    weight_decay=0.01,
    threshold=0.1,
    min_rows=8,
)
