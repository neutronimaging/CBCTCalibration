# Users manual for the cone-beam calibration

This manual shows how to run `scripts/xcal_geometry.py` for different kinds of scans, how to check the result and what to do when something goes wrong. How the fit works is explained in [xcal_geometry_fit.md](xcal_geometry_fit.md).

- [1. What you need](#1-what-you-need)
- [2. The standard calibration](#2-the-standard-calibration)
- [3. Which case do you have?](#3-which-case-do-you-have)
- [4. Check the result](#4-check-the-result)
- [5. Use the result](#5-use-the-result)
- [6. Troubleshooting](#6-troubleshooting)

## 1. What you need

**A scan of the ball phantom.** The phantom is a column of equal balls, placed off the rotation axis so that every ball moves on a circle.

- At least 3 balls are required. More balls spread over the image height give a better result; our scans had 10 to 22.
- Scan a full turn. Partial scans have not been tested.
- The balls must not overlap each other in the images.

**Reference images.** At least one dark current image (beam off) and one open beam image (no sample). About 10 of each is good, the script uses their median.

**Four numbers:**

| Number | Option | Default | If it is wrong |
|---|---|---|---|
| Radius of the ball circle [mm] | `--radius` | 25 | SOD is wrong by the same factor |
| Ball diameter [mm] | `--ball-diameter` | 2 | The scale check is wrong, and also SOD with `--scale ball` |
| Pixel size [mm] | `--pixel-size` | 0.139 | SDD is wrong by the same factor |
| Rotation angles | `--angle-key` or `--arc` | `sp2_ry`, 360 | Large residuals, wrong SOD, SDD and piercing point |

> **Note:** `--radius` is the radius of the circle, not its diameter. A wrong radius or pixel size does *not* make the fit look bad, see [section 4](#4-check-the-result).

Run all commands in the folder with `pixi.toml`.

## 2. The standard calibration

For FITS files named `xcal_*.fits` (projections), `xdc_*.fits` (dark current) and `xob_*.fits` (open beam):

```bash
pixi run calibrate --path /data/xcal --radius 25 --ball-diameter 2
```

The results are written to `/data/xcal/xcal_results`. A new run overwrites the previous results there, use `--outdir` to keep both.

Try new data with a quick run first. It uses every 20th projection and skips the bootstrap:

```bash
pixi run calibrate --path /data/xcal --radius 25 --ball-diameter 2 --step 20 --nboot 0 --outdir /data/quicktest
```

For the final result, use the default `--step 5` and `--nboot 200`.

## 3. Which case do you have?

| Case | What to do |
|---|---|
| My files have other names or are in other folders | [3.1](#31-other-file-names-or-folders) |
| My images are TIFF files | [3.2](#32-tiff-images) |
| The rotation angle is not in `sp2_ry` | [3.3](#33-other-or-missing-rotation-angles) |
| My images are downsampled or binned, or the balls are very small | [3.4](#34-downsampled-images-and-small-balls) |
| I don't know the circle radius well | [3.5](#35-the-circle-radius-is-uncertain) |
| The balls are not found, or there are other objects in the image | [3.6](#36-balls-are-not-found) |
| Balls leave the image during the scan | [3.7](#37-balls-leave-the-field-of-view) |

The cases can be combined, just add the options.

### 3.1 Other file names or folders

```bash
pixi run calibrate --path /data/scan01 --proj "ct_*.fits" --dc "refs/dark_*.fits" --ob "refs/flat_*.fits" --radius 25 --ball-diameter 2
```

- Always put the patterns in quotes.
- Patterns are relative to `--path`. Absolute paths such as `"/data/refs/dark_*.fits"` also work.
- Files are used in alphabetical order, so the numbers need leading zeros.
- The projection pattern must not match the reference images.

### 3.2 TIFF images

```bash
pixi run calibrate --path /data/scan01 --proj "ct_*.tif" --dc "dark_*.tif" --ob "flat_*.tif" --arc 360 --radius 25 --ball-diameter 2
```

- Give all three patterns, the defaults look for FITS files.
- Angles are not read from TIFF files, see [3.3](#33-other-or-missing-rotation-angles).
- Each file must contain one grey-level image with the raw grey levels.
- If the images were converted from FITS, make sure they were not flipped. A vertical flip changes ppy to `height - 1 - ppy`.

### 3.3 Other or missing rotation angles

If the angle is stored under another key in the FITS header:

```bash
pixi run calibrate --path /data/scan01 --angle-key "sample_position_1/sp1_ry" --radius 25 --ball-diameter 2
```

If there is no angle, the script assumes even steps from 0 to `--arc`. `--arc` is the angle of the **last** projection:

| Scan | Option |
|---|---|
| 361 projections, 1° steps, first and last at the same position | `--arc 360` |
| 360 projections, 1° steps | `--arc 359` |
| 720 projections, 0.5° steps | `--arc 359.5` |

The script prints the angle step it assumes. Compare it with your scan.

The direction of rotation does not matter, the script tries both.

### 3.4 Downsampled images and small balls

Multiply the pixel size by the downsampling or binning factor. For 0.139 mm pixels and a factor of 8:

```bash
pixi run calibrate --path /data/scan01_ds08 --proj "ct_*.tif" --dc "dark_*.tif" --ob "flat_*.tif" --pixel-size 1.112 --radius 25 --ball-diameter 2
```

- Ball shadows down to about 2 px have been tested. The images are interpolated automatically if the shadows are smaller than 16 px.
- ppx, ppy and COR are in pixels of the downsampled images. Convert them with `(x + 0.5) * factor - 0.5`.
- Don't use `--scale ball` if the shadows are smaller than 16 px. Their size can't be measured accurately and SOD may be off by several percent. The script prints a warning.

The same scan at different resolutions gave (full model, 2 mm balls, R = 25 mm):

| Factor | Ball shadow | SOD | SDD |
|---:|---:|---:|---:|
| 1 | 33.9 px | 566.81 mm | 1386.63 mm |
| 4 | 8.3 px | 566.85 mm | 1386.73 mm |
| 8 | 4.1 px | 566.70 mm | 1386.39 mm |
| 16 | 2.1 px | 566.71 mm | 1386.02 mm |

### 3.5 The circle radius is uncertain

The projections alone can't tell a small phantom close to the source from a large one further away. One known length is needed. By default this is the circle radius. If you trust the ball diameter more, use:

```bash
pixi run calibrate --path /data/xcal --radius 5 --ball-diameter 1 --scale ball
```

- SOD then scales with the ball diameter: 1 % error in the diameter gives 1 % error in SOD.
- SDD, ppx, ppy, COR and the tilts are the same with both scales.
- The value of `--radius` is then only a start value and is compared with the result.

Give the tolerances if you know them, they are included in the uncertainty of SOD: `--radius-tol` (default 0.01 mm) or, with `--scale ball`, `--ball-diameter-tol` (default 0.005 mm).

### 3.6 Balls are not found

Look at this line of the output:

```
Ball shadow diameter ~ 33.9 px (from 22 equal round blobs)
```

The number of blobs should be close to the number of balls, and the diameter should match what you see in the images. If not, measure the shadow in an image viewer and set it:

```bash
pixi run calibrate --path /data/xcal --radius 25 --ball-diameter 2 --ball-px 34
```

The value should be right within about 20 %.

Sample holders and container walls are normally no problem, also when the balls pass in front of a wall. Balls are missed if they overlap each other, or if they are hidden by an object that lets almost no radiation through.

### 3.7 Balls leave the field of view

A ball is used if it is seen in at least half of the used projections. Projections in which it is cut off by the image edge are skipped. To also use balls that are seen less often:

```bash
pixi run calibrate --path /data/xcal --radius 25 --ball-diameter 2 --min-coverage 0.3
```

## 4. Check the result

Go through these points before you use the numbers.

**1. All balls are found.** `22 balls kept` should be the number of balls that are visible during the scan.

**2. The trajectories fit.** In `trajectories.png`, every ball must have one ellipse and the red points must lie on it.

![Detected balls and fitted trajectories](fig/manual-trajectories.png)

**3. The residuals are small.** Look at `fit rms`. For ball shadows of about 30 to 60 px, our good scans had 0.07 to 0.16 px. With downsampled images, the values were 0.01 to 0.03 px of the larger pixels. In `residuals.png`, small jumps that are the same for all balls are normal. In the example below, they are at the angles where the balls pass the edges of the container wall.

![Residuals of a good calibration](fig/manual-residuals.png)

**4. The scale check agrees.** This is the only check that shows a wrong radius or ball diameter:

```
ball diameter 2.0 mm implies R = 25.002 +/- 0.068 mm  (nominal 25.0 +/- 0.01 mm)
```

If the two radii disagree, one of your numbers is wrong. A factor of 2 usually means that the diameter of the circle was used as radius, or a wrong ball diameter.

**5. SDD is plausible.** Compare it with a rough measurement. Nothing in the fit shows a wrong pixel size. If SDD is too small by a factor of 2, 4 or 8, the images are probably binned or downsampled.

**What typical mistakes look like** (same scan as in [3.4](#34-downsampled-images-and-small-balls), factor 8, correct values SOD 567 mm and SDD 1388 mm):

| Mistake | fit rms u | SOD | SDD | How to notice |
|---|---:|---:|---:|---|
| none | 0.014 px | 567 mm | 1388 mm | |
| `--arc 359` instead of 360 | 0.085 px | 569 mm | 1393 mm | residuals 6 times larger |
| `--arc 355` instead of 360 | 0.42 px | 575 mm | 1394 mm | residuals 30 times larger, ppx far from COR |
| Circle diameter used as `--radius` | 0.014 px | 1134 mm | 1388 mm | only by the scale check |
| Pixel size not adapted | 0.014 px | 567 mm | 173 mm | only by SDD |

## 5. Use the result

### The files

| File | Content |
|---|---|
| `geometry.txt` | The report, also shown on the screen |
| `geometry_reduced.json` | Reduced model, for reconstruction without detector tilt |
| `geometry_full.json` | Full model with detector tilts |
| `trajectories.png`, `residuals.png` | Plots to check the fit |
| `bootstrap.png` | Spread of the bootstrap results (not with `--nboot 0`) |
| `ball_positions.csv` | Position, shadow diameter and residuals of every ball in every used projection |

### Full or reduced model?

- **Reduced model:** assumes that the detector is not tilted, like most reconstruction programs (FDK). Use this one if your program has no input for the detector tilt.
- **Full model:** includes the tilts η (about the horizontal axis) and θ (about the vertical axis). Use it only if your program can take these tilts into account.

Always take all values from the same model. ppx and ppy differ a lot between the models, because a small tilt and a shift of the piercing point look almost the same: 0.1° of tilt corresponds to about 17 px in the example above at full resolution. SOD, SDD and COR hardly differ.

A leaning ball column looks like a detector tilt. The full model reads it as η, the reduced model reports it as `radial lean of the ball column`. A large η does therefore not prove that the detector is tilted.

### The values

| Reconstruction parameter | In the JSON file |
|---|---|
| Source object distance | `parameters.SOD.value` [mm] |
| Source detector distance | `parameters.SDD.value` [mm] |
| Piercing point | `parameters.ppx.value`, `parameters.ppy.value` [px] |
| Centre of rotation | `cor_px` [px], at the row ppy |
| Tilt of the rotation axis in the image | `axis_tilt_deg` [deg] |
| Magnification | `magnification` |

ppx is the column and ppy the row in the image as it is stored in the file. Both start at 0 in the centre of the first pixel. If you crop, bin or rotate the images for the reconstruction, convert the values too.

For example, in Python:

```python
import json

with open("/data/xcal/xcal_results/geometry_reduced.json") as f:
    geo = json.load(f)
sod = geo["parameters"]["SOD"]["value"]
sdd = geo["parameters"]["SDD"]["value"]
cor = geo["cor_px"]
```

### The uncertainties

`sigma_total` is one standard deviation. It combines the scatter of the data with the tolerances of the radius or ball diameter and the pixel size. It does not cover wrong input values. The pixel size tolerance is 0 by default, set it with `--pixel-tol`.

With `--nboot 0`, `sigma_boot` is `NaN` in the JSON files. Python reads this, but some other programs don't. The uncertainties are then usually too small, so use the bootstrap for final results.

## 6. Troubleshooting

| Message or symptom | Reason and solution |
|---|---|
| `Reference images not found` | The path, `--dc` or `--ob` is wrong. Check the path first: the script creates a missing folder, so a mistyped path leaves a new folder with an empty `xcal_results`. |
| `No projections match ...` | `--proj` is wrong. For TIFF, give the pattern with `.tif`. |
| `zsh: no matches found` | The pattern is not in quotes. |
| `no round dark blobs found` | The ball size could not be estimated. Set it with `--ball-px`, and check that dark current and open beam images are not swapped. |
| `need at least one array to concatenate` | No balls were found in any projection. `--ball-px` is probably wrong, try without it. |
| `Only ... balls were found in at least 50% of the projections` | See [3.6](#36-balls-are-not-found) and [3.7](#37-balls-leave-the-field-of-view). |
| `multi-page TIFF is not supported` | Save the images as one file per projection. |
| `Ball shadows of ... px are too small for an accurate size` | Only important with `--scale ball`. Use `--scale radius`, see [3.4](#34-downsampled-images-and-small-balls). |
| Large residuals for all balls | Wrong angles. Check the printed angle step, `--arc` and `--angle-key`. |
| Large residuals for a few balls | Wrong detections, see `trajectories.png` and [3.6](#36-balls-are-not-found). |
| Good fit, but SOD is wrong | Wrong `--radius` or `--ball-diameter`. Look at the scale check. |
| Good fit, but SDD is wrong | Wrong `--pixel-size`. |
| The run takes too long | Use a larger `--step`, or `--nboot 0` for tests. |

All options are listed in the [README](../../README.md#all-arguments) and with `pixi run calibrate --help`.
