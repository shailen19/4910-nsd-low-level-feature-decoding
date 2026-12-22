project/
├── 00_download_data.ipynb          (in this repo)
├── 01_targets.ipynb                (in this repo)
├── 02_allway.ipynb                 (in this repo)
├── 03_results.ipynb                (in this repo)
├── nets.py                         (in this repo)   ← from nets import BrainConv, BrainUNet   (02)
│
├── lord/                           (not included: LoRD + lab scripts)
│   ├── __init__.py
│   ├── targets.py                  ← from lord import targets            (01, 02)
│   ├── features.py                 ← from lord import features           (01)
│   ├── classes.py                  ← from lord import classes            (01)
│   ├── ridge.py                    ← per_sample_r, top1, bits, ALPHAS    (02)
│   ├── download.py                 ← run by 00_downloa  (--dataset coco)
│   ├── download_NSD.py             ← run by 00_downloa  (subjects 1, 2, 5, 7)
│   └── unzip_NSD.py                ← run by 00_downloa
│
├── data/                           
│   ├── nsd/                                         made by 00_downloa
│   │   ├── train/train_subj01_0 … train_subj01_17/
│   │   ├── val/val_subj01_0/
│   │   └── test/test_subj01_0, test_subj01_1/
│   │       └── sample000000300.jpg                  the image
│   │           sample000000300.coco73k.npy          NSD id
│   │           sample000000300.nsdgeneral.npy       voxels (3 viewings)
│   ├── raw/                                         made by 00
│   │   ├── coco/annotations/instances_train2017.json
│   │   ├── coco/annotations/instances_val2017.json
│   │   └── nsd_to_coco/nsd_stim_info_merged.csv     NSD id → COCO id
│   └── derived/subj01/ (subj02, subj05, subj07)     made by 01_targets, read by 02_allway
│       ├── train.npz, val.npz, test.npz             NSD ids + voxels
│       ├── train_images.npy, val_images.npy, test_images.npy
│       ├── maps/{split}_{map}.npy                   e.g. maps/test_contrast.npy
│       └── contours/{split}_contours.npy            PiDiNet (subject 1 only)
│
├── results/                                         made by 02_allway, read by 03_results
│   ├── results.csv                                  val + test scores, every model
│   ├── sweep.csv                                    CNN tuning grid
│   ├── bootstrap_test.csv                           ensemble vs ridge on test
│   ├── subj01/ … subj07/                            saved predictions (.npz)
│   └── tables/*.tex                                 made by 03_results
│
├── figures/subj01_val_maps_examples.png             made by 01_targets
└── logs/
    ├── targets_log.txt                              written by 01_targets
    └── allway_log.txt                               written by 02_allway
