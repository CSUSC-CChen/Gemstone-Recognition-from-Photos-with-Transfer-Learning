# Museum test set

A small real-world test set, to check whether a model trained on web images still works on photos a person takes. It is used only for testing, never for training or tuning.

## Contents

* 57 photos of 54 cut stones from 22 Kaggle classes.
* Stones on public display in the Robert Procop Gem and Mineral Hall, Natural History Museum of Los Angeles County, photographed with an iPhone, without flash, through the case glass (November 2026).
* Labels come from the museum's display cards.
* The photos are not included in this public repository while permission from the Natural History Museum of Los Angeles County is pending. `labels.csv` and `manifest.csv` describe every photo, and the report describes the set in detail. The photos are available from the author on request.

| Stones per class | Classes |
|---|---|
| 6 | Topaz, Zircon |
| 4 | Peridot, Sapphire Blue, Spessartite, Spinel |
| 3 | Sapphire Yellow |
| 2 | Amethyst, Aquamarine, Chrysoberyl, Morganite, Ruby, Sapphire Pink, Sapphire Purple, Tourmaline |
| 1 | Alexandrite, Emerald, Fluorite, Kunzite, Spodumene, Tanzanite, Tsavorite |

## Folders and files

| Path | In git | Contents |
|---|---|---|
| `photos/` | no | the test set: cropped, resized, EXIF removed (withheld pending museum permission) |
| `labels.csv` | yes | one row per photo in `photos/` (written by the build script) |
| `manifest.csv` | yes | the hand-written input to the build script |
| `viewpoint/` | no | side views of 4 stones, for the viewpoint test (optional when rerunning) |
| `raw/` | no | the cropped photos straight from the phone (still contain GPS data) |
| `reference/` | no | stones with no Kaggle class, such as phenakite and phosphophyllite |
| `cards/` | no | photos of display cards and label panels, kept as label evidence |

The folders marked "no" are listed in `.gitignore`. The original photos in `raw/`, `viewpoint/`, and `cards/` carry location data, and `photos/` is withheld until the museum gives permission.

## How the photos were chosen

* Only cut stones whose card names a Kaggle class. Rough crystals, stones with no matching class, and photos too blurry or blocked to use were left out.
* Each photo is cropped to the stone with a small margin. Card text, neighboring stones, and visitors are cropped out. In one photo a neighboring stone was removed with the iPhone Clean Up tool, noted in `labels.csv`.
* For a group display under one card (the spessartine case), at most 3 stones were cropped, so one display does not dominate a class.
* Extra angles of the same stone share one `object_id`. Results are reported per stone, with predicted probabilities averaged over the stone's photos.

## Labels

* `kaggle_class` is the card's name mapped to the Kaggle class.
* For 6 stones the card names only "sapphire" or "ruby and sapphire". Their color class (Ruby, Sapphire Blue, Pink, Purple, or Yellow) was assigned by eye, and their notes say "observed hue". The final notebook reports accuracy with and without these stones.
* The `notes` column records anything unusual: catalog numbers, soft focus, glare, camera color shift (for example, the emerald appears teal), and similar.

## Building the test set

1. Put the cropped phone photos in `raw/`.
2. Fill in `manifest.csv`, one row per photo, angles of a stone in order:

   | Column | Meaning |
   |---|---|
   | `original` | file name in `raw/`, for example `IMG_8928.jpg` |
   | `object_id` | one ID per physical stone, for example `topaz_museum01` |
   | `display_label` | what the card says |
   | `kaggle_class` | matching Kaggle class name, or blank if there is none |
   | `type` | `faceted`, `cabochon`, or `rough` |
   | `source` | `museum` or `own` |
   | `notes` | anything unusual |

3. From the repo root, run:

   ```
   python scripts/build_museum_set.py
   ```

   It renames each photo to `<object_id>_<type>_a<NN>.jpg`, resizes the longer side to 1024 pixels, removes EXIF data (including GPS), writes `photos/` and `labels.csv`, and warns about any `kaggle_class` not found in `data/splits/train.csv`. 
