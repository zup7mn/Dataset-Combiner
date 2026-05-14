"""
Build a unified YOLO-format dataset from one or more source datasets.

Supports dropping classes, merging classes under a single label,
train-only sources (no val/test split), and evaluation-only class
filtering.  The output directory contains symlinked images, remapped
label files, and both ``dataset.yaml`` / ``data.yaml`` descriptors
compatible with Ultralytics and Roboflow directory layouts.
"""

from pathlib import Path
import shutil
import random
import yaml
from math import ceil


from pydantic import BaseModel, Field, model_validator

ALLOWED_DELETES = {"train", "val", "test", "valid", "data.yaml", "dataset.yaml", "images", "labels"}
OUTPUT_DESTINATION = Path(__file__).parent / "created_datasets"


class MergeRule(BaseModel):
    """
    A datamodel to make sure that our merge rules are valid
    """
    sources: list[str]
    target: str


class DatasetConfig(BaseModel):
    """
    A datamodel to make sure that our dataset config is valid
    drop_classes, merge_rules, drop_eval_classes should be empty or lists of strings
    """
    primary_sources: list[Path]
    train_only_sources: list[Path] = Field(default_factory=list)
    seed: int = Field(default=42)
    test_frac: float = Field(ge=0.0, le=1.0)
    val_frac: float = Field(ge=0.0, le=1.0)
    use_new_train_only_classes: bool = Field(default=False)
    drop_classes: list[str] = Field(default_factory=list)
    merge_rules: list[MergeRule] = Field(default_factory=list)
    drop_eval_classes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def test_and_val_splits_leave_train_mass(self) -> "DatasetConfig":
        """
        ensure that test and val splits leave some data for the train split.
        """
        if self.test_frac + self.val_frac >= 1.0:
            raise ValueError(
                "test_frac + val_frac must be less than 1"
                f"got test_frac={self.test_frac}, val_frac={self.val_frac}, sum={self.test_frac + self.val_frac}"
            )
        return self
    
    @model_validator(mode="after")
    def merge_sources_not_in_drop_classes(self) -> "DatasetConfig":
        """
        Make sure that the sources in the merge rules are not in the drop classes
        """
        for rule in self.merge_rules:
            for source_name in rule.sources:
                if source_name in self.drop_classes:
                    raise ValueError(f"Source {source_name} is in merge_rules and in drop_classes")
        return self


class SourceDataset():
    """
    A class for loading the source dataset and making splits as appropriate
    """
    def __init__(self, root: Path, rng: random.Random):
        """
        Load a source dataset directory.

        Parameters
        ----------
        root : Path
            Root directory of the source dataset.  Must contain an
            ``images/`` folder, a ``labels/`` folder, and either a
            ``dataset.yaml`` or ``data.yaml`` with class-name mappings.
        rng : random.Random
            Seeded RNG used for shuffling before train/val/test splits.
        """
        self.root = root
        self.rng = rng
        self.id_name_map = self.load_id_name_map()
        self.name_id_map = {name: id for id, name in self.id_name_map.items()}
        self.pairs: list[tuple[Path, Path]] = self.load_sample_pairs()
        self.total_pairs = len(self.pairs)
        self.split_pairs = None

    def load_id_name_map(self) -> dict[int, str]:
        """
        Returns a dictionary mapping ids to class names. Used when re-classifying samples when making the new dataset.
        Allows remapping class names to new names or dropping classes.
        """
        try:
            try: # load data.yaml as a backup if dataset.yaml is not found
                with open(self.root / "dataset.yaml") as f:
                    dataset_config = yaml.safe_load(f)
            except FileNotFoundError:
                with open(self.root / "data.yaml") as f:
                    dataset_config = yaml.safe_load(f)
        except Exception as e:
            raise ValueError(f"Error loading dataset.yaml or data.yaml in {self.root}: {e}")
        
        id_name_map = dataset_config.get("names")
        if isinstance(id_name_map, dict):
            return id_name_map
        elif isinstance(id_name_map, list):  # ensures compatibility with roboflow layout and others
            return {id: name for id, name in enumerate(id_name_map)}
        else:
            raise ValueError(f"Unexpected id_name_map in {self.root / 'dataset.yaml'}")

    def load_sample_pairs(self):
        """
        Loads a list of the image/label pairs.
        """
        pairs: list[tuple[Path, Path]] = []
        for image_path in (self.root / "images").glob("*.*"): # ADDING ONLY SAMPLES WITH LABELS!!!! IF YOU WANNA INCLUDE UNLABELED SAMPELS, YOU NEED TO CREATE BLANK LABELS
            label_path = self.root / "labels" / f"{image_path.stem}.txt"
            pairs.append((image_path, label_path))
        return pairs

    def make_train_val_test_splits(self, val_frac: float, test_frac: float):
        """
        Makes the train, val, and test splits.
        """
        n_test = int(ceil(self.total_pairs * test_frac)) ## make sure we usually round up
        n_val = int(ceil(self.total_pairs * val_frac))
        n_train = max(0, self.total_pairs - n_test - n_val)

        self.rng.shuffle(self.pairs)

        self.split_pairs = {
            "train": self.pairs[:n_train],
            "val": self.pairs[n_train:n_train+n_val],
            "test": self.pairs[n_train+n_val:]
        }

def load_config(dataset_config_path: Path) -> DatasetConfig:
    """
    Loads the dataset config from a yaml file.
    """
    with open(dataset_config_path, "r") as f:
        raw = yaml.safe_load(f)
    tos = raw.get("train_only_sources") or []
    return DatasetConfig.model_validate(
        {
            "primary_sources": [Path(p) for p in raw["primary_sources"]],
            "train_only_sources": [Path(p) for p in tos if p is not None],
            "seed": raw.get("seed", 42),
            "test_frac": raw["test_frac"],
            "val_frac": raw["val_frac"],
            "use_new_train_only_classes": raw.get("use_new_train_only_classes", False),
            "drop_classes": raw.get("drop_classes") or [],
            "merge_rules": raw.get("merge_rules") or [],
            "drop_eval_classes": raw.get("drop_eval_classes") or [],
        }
    )


    
def make_dataset(config_path: Path):
    """
    Build a merged, remapped YOLO dataset from a config file.

    High-level pipeline:

    1. Parse *config_path* into a ``DatasetConfig``.
    2. Load every source dataset and collect the unified class-name set
       (after drops and merges).
    3. Randomly split each source into train / val / test.
    4. Write remapped label files and symlink images into the output
       directory at ``OUTPUT_DESTINATION / <config_stem>``.
    5. Append train-only sources (no val/test split).
    6. Write ``dataset.yaml`` / ``data.yaml`` and create Roboflow-style
       layout symlinks.

    Parameters
    ----------
    config_path : Path
        Path to a YAML config file parseable by ``load_config``.

    Returns
    -------
    dict
        Keys ``config`` (the parsed ``DatasetConfig``), ``counts``
        (per-split sample counts), and ``class_counts`` (per-split,
        per-class annotation counts).
    """
    config = load_config(config_path)  

    rng = random.Random(config.seed)

    # build the rule for merging classes
    merge_map: dict[str, str] = {}
    for rule in config.merge_rules:
        for source_name in rule.sources:
            merge_map[source_name] = rule.target


    # as we build the set of soruces, we also build the list of class names that we will keep
    output_class_names: list[str] = list() # use list to maintain order of classes

    val_frac = config.val_frac
    test_frac = config.test_frac

    sources: list[SourceDataset] = []
    for source_path in config.primary_sources:
        source_dataset = SourceDataset(source_path, rng)
        for class_name in source_dataset.id_name_map.values():
            output_class_name = merge_map.get(class_name, class_name)
            if output_class_name not in config.drop_classes and output_class_name not in output_class_names: # ensure we don't add the same class name twice
                output_class_names.append(output_class_name)
        sources.append(source_dataset)
    
    if config.use_new_train_only_classes: # if true, we add the train only class sources to the created dataset
        for source_path in config.train_only_sources:
            source_dataset = SourceDataset(source_path, rng)
            for class_name in source_dataset.id_name_map.values():
                output_class_name = merge_map.get(class_name, class_name)

                new_class_added = False
                if output_class_name not in config.drop_classes and output_class_name not in output_class_names:
                    output_class_names.append(output_class_name)
                    new_class_added = True
            if new_class_added:
                print(
                    f"Added new class {output_class_name} that is unique to the train only source {source_path} to the created dataset! \n Be careful, this might cause problems if your source datasets have unlabeled instances of these train-only classes!"
                    )
            sources.append(source_dataset)

    # now we make a dict to map class names to ids
    output_class_name_to_id_map: dict[str, int] = {name: id for id, name in enumerate(output_class_names)}

    name = config_path.stem

    output_parent = OUTPUT_DESTINATION / name

    # clean previous version
    if output_parent.exists():
        # be careful how you do this, I accidentally deleted my entire project folder with a typo here!!!!!

        existing_items = {item.name for item in output_parent.iterdir()}
        remaining = existing_items - ALLOWED_DELETES
        if remaining:
            raise ValueError(f"Cannot delete {remaining} from {output_parent}")
        else:
            shutil.rmtree(output_parent)
            output_parent.mkdir(parents=True)

    counts = {split: 0 for split in ("train", "val", "test")}
    class_counts = {s: {name: 0 for name in output_class_names} for s in counts}
    
    # populate the splits
    for source in sources:
        source.make_train_val_test_splits(val_frac, test_frac)
    
    for split in ("train", "val", "test"):
        # make output directories

        images_dest = output_parent / "images" / split
        labels_dest = output_parent / "labels" / split
        if images_dest.exists():
            shutil.rmtree(images_dest)
        if labels_dest.exists():
            shutil.rmtree(labels_dest)
        images_dest.mkdir(parents=True, exist_ok=True)
        labels_dest.mkdir(parents=True, exist_ok=True)

        for source in sources:
            for image_path, label_path in source.split_pairs[split]:
                read_lines = label_path.read_text().strip().splitlines()
                new_lines = []
                for obj in read_lines:
                    parts = obj.split()
                    object_id = int(parts[0])
                    og_name = source.id_name_map[object_id]
                    ## check for drop_eval_classes before 
                    if og_name in config.drop_eval_classes and (split == "val" or split == "test"):
                        continue
                    new_name = merge_map.get(og_name, og_name) # merge_map is a dict of old name to new name
                    if new_name not in config.drop_classes:
                        object_id = output_class_name_to_id_map[new_name]
                        new_lines.append(f"{object_id} {parts[1]} {parts[2]} {parts[3]} {parts[4]}")
                        class_counts[split][new_name] += 1
                # prefix output filenames with the source dataset name to prevent collisions across sources
                out_image_name = f"{source.root.name}__{image_path.name}"
                out_label_name = f"{source.root.name}__{label_path.name}"
                (images_dest / out_image_name).symlink_to(image_path)

                (labels_dest / out_label_name).write_text(("\n".join(new_lines) + "\n") if new_lines else "")

                counts[split] += 1
    

    for train_only_path in config.train_only_sources:

        images_dest = output_parent / "images" / "train" # reset the destination paths to train for the train only sources
        labels_dest = output_parent / "labels" / "train"

        source = SourceDataset(train_only_path, rng)

        for image_path, label_path in source.pairs:
            read_lines = label_path.read_text().strip().splitlines()
            new_lines = []
            for obj in read_lines:
                parts = obj.split()
                object_id = int(parts[0])
                og_name = source.id_name_map[object_id]
                new_name = merge_map.get(og_name, og_name)
                if new_name not in config.drop_classes:
                    object_id = output_class_name_to_id_map[new_name]
                    new_lines.append(f"{object_id} {parts[1]} {parts[2]} {parts[3]} {parts[4]}")
                    class_counts["train"][new_name] += 1

            # prefix output filenames with the source dataset name to prevent collisions across sources
            out_image_name = f"{source.root.name}__{image_path.name}"
            out_label_name = f"{source.root.name}__{label_path.name}"
            (labels_dest / out_label_name).write_text(("\n".join(new_lines) + "\n") if new_lines else "") # if new_lines is empty, write an empty string
            (images_dest / out_image_name).symlink_to(image_path)
            counts["train"] += 1
    
    # write dataset.yaml and data.yaml
    dataset_yaml_data = {
        "path": str(output_parent),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(output_class_names),
        "names": {id: name for name, id in output_class_name_to_id_map.items()},
    }
    with open(output_parent / "dataset.yaml", "w") as f:
        yaml.dump(dataset_yaml_data, f, default_flow_style=False, sort_keys=False)
    (output_parent / "data.yaml").symlink_to("dataset.yaml")

    ## add roboflow layout symlinks
    for split in ("train", "test"):

        (output_parent / split).mkdir(parents=True, exist_ok=True)
        (output_parent / split / "images").symlink_to(output_parent / "images" / split)
        (output_parent / split / "labels").symlink_to(output_parent / "labels" / split)

    if val_frac > 0:
        (output_parent / "valid").mkdir(parents=True, exist_ok=True)
        (output_parent / "valid" / "images").symlink_to(output_parent / "images" / "val")
        (output_parent / "valid" / "labels").symlink_to(output_parent / "labels" / "val")

    print(f"Counts: {counts}")
    print(f"Class counts: {class_counts}")

    return {
        "config": config,
        "counts": counts,
        "class_counts": class_counts,
    }

if __name__ == "__main__":
    import sys
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("default.yaml")
    make_dataset(config_path)