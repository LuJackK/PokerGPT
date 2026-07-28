"""Streaming PHH/PHHS preprocessing for PokerGPT."""

__version__ = "0.8.1"
ARTIFACT_FORMAT = "pluribus_6max_100bb_spr_position_single_decision_v5"
PLURIBUS_HERO_DATASET_IDENTITY = "pluribus_6max_100bb_pluribus_hero_only_v1"
PLURIBUS_HERO_PROVENANCE = "trajectory_provenance.jsonl"
PLURIBUS_HERO_EXPECTED_SPLITS = {
    "train": {"trajectories": 8355, "decisions": 12952, "postflop_decisions": 4199},
    "val": {"trajectories": 987, "decisions": 1511, "postflop_decisions": 478},
    "test": {"trajectories": 493, "decisions": 706, "postflop_decisions": 193},
}
PREPARED_OUTPUT_NAMES = (
    "train.bin",
    "train_loss_mask.bin",
    "train.idx",
    "val.bin",
    "val_loss_mask.bin",
    "val.idx",
    "test.bin",
    "test_loss_mask.bin",
    "test.idx",
    "meta.pkl",
    "stats.json",
    "parse_errors.jsonl",
    "audit_samples.jsonl",
)
