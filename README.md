# Dataset-Combiner

## Introduction

This is a helpful utility to create custom YOLO and Roboflow style datasets from multiple YOLO style "source" datasets. It supports dropping certain classes entirely, "merging" different classes into a single class (e.g. joining "man" and "woman" into one "human" class), dropping certain classes from evaluation splits, and more!

This is one of my first meaningful python projects, so constructive criticism is welcome! 

## Usage

Install the requirements (you also need python version 3.9+):

```bash
pip install -r requirements.txt
```

Modify `default.yaml` to suit your purposes (or create your own `.yaml` config), then run:

```bash
python make_dataset.py
```

Or, if you made your own config:

```bash
python make_dataset.py path/to/your/config.yaml
```

### Source dataset format

All source datasets must be in YOLO format with the following structure:

```
source_name/
├── images/        # image files
├── labels/        # .txt files with the same stem as each image
└── dataset.yaml   # (or data.yaml) must have a `names` field to define the dataset's classes
```

## Making a config file

Config files look like this:

```yaml
primary_sources:    # these sources are the normal ones, and will be subject to splitting according to test_frac and val_frac
  - sources/primary_dataset_a
  - sources/primary_dataset_b

train_only_sources: # these sources will only be put in the train split in their entirety
  - sources/train_only/hard_negatives
  - sources/train_only/extra_labeled_train
  - sources/train_only/synthetic_or_augmented

use_new_train_only_classes: false # should probably always be false, read default.yaml for more details

seed: 42        # seed to make the splits deterministic
test_frac: 0.1  # fraction of data from primary sources to be put in the test split
val_frac: 0.2   # fraction of data from primary sources to be put in the val split

drop_classes:   # these classes will be dropped from ALL sources across ALL splits
  - puppy

merge_rules:    # we combine the classes in "sources" to be the "target" class in the created dataset
  - sources: [man, woman]
    target: person
  - sources: [cat, dog]
    target: animal

drop_eval_classes: [] # these classes are dropped only from the evaluation splits (eg, test and val)
```

## Techincal Notes:
- I decided to map classes to id numbers in the created dataset based on the order in which the source datasets appear, and thereby the order of the classes in in the dataset.yaml file of each source. This is so make sure that adding a primary source dataset with previously unseen classes doesn't mess up the order of those classes in the newly created dataset. One caveat to this is if `use_new_train_only_classes` is true (don't do this!), then the classes added by the train only sets will be moved around.

- Images are symlinked to cut down on storage, but all the labels are rewritten, since labels are frequently altered.

#### Clanker Disclaimer
AI agents (claude) helped with writing a first draft of the code, debugging, formatting, and writing docstrings. I wrote myself the logic in the `make_dataset` function, so any bugs there are my own fault!
