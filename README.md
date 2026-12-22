This is the structure of the project folder. You need three things:

- **Main folder**: the 4 notebooks and `nets.py` 
- **`lord/`**: the LoRD and lab scripts
- **`data/`**: everything the notebooks download and build
```
project/
├── 00_download_data.ipynb          (in this repo)
├── 01_targets.ipynb                (in this repo)
├── 02_allway.ipynb                 (in this repo)
├── 03_results.ipynb                (in this repo)
├── nets.py                         (in this repo)   imported by 02_allway
│
├── lord/                            (not included: LoRD lab scripts)
│   ├── targets.py                    used by 01_targets, 02_allway
│   ├── features.py                   used by 01_targets
│   ├── classes.py                    used by 01_targets
│   ├── ridge.py                      used by 02_allway
│   ├── download.py                   run by 00_download_data (COCO)
│   ├── download_NSD.py               run by 00_download_data (subjects 1, 2, 5, 7)
│   └── unzip_NSD.py                  run by 00_download_data
│
├── data/                           
│   ├── nsd/{train,val,test}/                                 made by 00_download_data
│   │   └── sampleXXXX.jpg                                    image
│   │       sampleXXXX.coco73k.npy                            NSD id
│   │       sampleXXXX.nsdgeneral.npy                         voxels (3 viewings)
│   ├── raw/                                                  made by 00_download_data
│   │   ├── coco/annotations/instances_{train,val}2017.json
│   │   └── nsd_to_coco/nsd_stim_info_merged.csv              NSD id → COCO id
│   └── derived/subjXX/                                       made by 01_targets, read by 02_allway
│       ├── {split}.npz                                       NSD ids + voxels
│       ├── maps/{split}_{map}.npy                            feature maps
│       └── contours/                                         PiDiNet (subject 1 only)
│
├── results/                                                  made by 02_allway, read by 03_results
│   ├── results.csv                                           val + test scores
│   ├── sweep.csv                                             CNN tuning grid
│   ├── bootstrap_test.csv                                    ensemble vs ridge
│   └── tables/*.tex                                          made by 03_results
│
└── logs/                                                     written by 01_targets, 02_allway
```
## How to run
Keep the 4 notebooks and nets.py together in the main project folder. Run the notebooks from there, in order.

**1. `00_download_data`**
Downloads everything into `data/`:
- the NSD files for subjects 1, 2, 5 and 7 are downloaded to the the directory `data/nsd/` 
- the COCO object annotations download to the directory `data/raw/coco/`
- `nsd_stim_info_merged.csv`, which maps each NSD image to its COCO image in the directory `data/raw/nsd_to_coco/`

**2. `01_targets`**
Builds the voxel inputs and derives all 7 feature maps: **contrast, colour, orientation, spatial frequency, edges, curvature and shape.** Everything is stored in `data/derived/`.

**3. `02_allway`**
Runs all the models:
- ridge regression, picking the best alpha on validation
- the CNN, the CNN ensemble (5 seeds) and the U-Net
- shows the tuning on validation, then the scores on test
- the paired bootstrap of the ensemble against ridge is measured

Results are saved in `results/`.

**4. `03_results`**
Reads the saved results and prints the tables.
