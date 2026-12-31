# CBCTCalibration
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.15222362.svg)](https://doi.org/10.5281/zenodo.15222362)

## Aim/Object: 
To measure the geometry parameters from a sparse projection data set of a stack of
beads.
In cone-beam tomography, the projections are distorted by the perspective the divergent
beam is producing. This means that geometry is essential to the successful
reconstruction of tomography. The center of rotation and the pixel size (this is only
needed to scale the attenuation coefficients) which is the only information required for
parallel beam reconstruction. For cone-beam reconstruction, you further need to know the
distances from the source to the sample (object), the distance from the source to the detector
(SDD). These parameters define the magnification of the configuration and would in
principle be sufficient for the reconstruction. The beam usually doesn’t hit the detector
perpendicularly, therefore we also need to know the position of the piercing point on the
detector px and py.

### Parameters needed for a clean reconstruction: 

1. COR - Center of Rotation 
2. CTilt - Tilt of the Rotation Axis
3. SOD - Source Object Distance
4. SDD - Source Detector Distance
5. PP - Piercing Point 

## Run a calibration

The best way to calibrate the geometry is to use the pixi runner (https://pixi.prefix.dev/latest/).

```bash
pixi run calibrate --path /data/xcal --radius 25 --ball-diameter 2
```

This reads the images in `/data/xcal` and expects the default file names:

| Images | Option | Default pattern | Example file |
|---|---|---|---|
| Projections | `--proj` | `xcal_*.fits` | `xcal_00001.fits` |
| Dark current | `--dc` | `xdc_*.fits` | `xdc_00001.fits` |
| Open beam (flat field) | `--ob` | `xob_*.fits` | `xob_00001.fits` |

The [users manual](scripts/docs/xcal_users_manual.md) describes how to handle different kinds of scans, how to check the result and what to do when something goes wrong.

### Examples

#### Specify file names

Use `--proj`, `--dc` and `--ob` if your files have other names. For files named
`ct_00001.fits`, `dark_00001.fits` and `flat_00001.fits`:

```bash
pixi run calibrate --path /data/scan01 --proj "ct_*.fits" --dc "dark_*.fits" --ob "flat_*.fits" --radius 25 --ball-diameter 2
```

The patterns are relative to `--path`, so they can include subfolders:

```bash
pixi run calibrate --path /data/scan01 --proj "projections/ct_*.fits" --dc "refs/dark_*.fits" --ob "refs/flat_*.fits" --radius 25 --ball-diameter 2
```

A pattern with an absolute path is used as it is, e.g. for reference images shared by several scans:

```bash
pixi run calibrate --path /data/scan01 --proj "ct_*.fits" --dc "/data/refs/dark_*.fits" --ob "/data/refs/flat_*.fits" --radius 25 --ball-diameter 2
```

Some things to keep in mind:

- Put the patterns in quotes, otherwise the shell may expand the `*` itself.
- `*` matches any text, `?` one character and `[0-9]` one digit.
- The files are used in alphabetical order, so the numbers need leading zeros (`ct_00002.fits`, not `ct_2.fits`).
- The projection pattern must not match the reference images. Avoid `--proj "*.fits"` if all files are in the same folder.

#### TIFF images

Images can be FITS or TIFF (`.tif`, `.tiff`), chosen by the file extension. The default patterns are for FITS, so specify all three patterns for TIFF:

```bash
pixi run calibrate --path /data/scan01 --proj "ct_*.tif" --dc "dark_*.tif" --ob "flat_*.tif" --arc 360 --radius 25 --ball-diameter 2
```

- The rotation angles are not read from TIFF files. They are spread evenly from 0 to `--arc`, which is the angle of the *last* projection: use `--arc 360` for 361 projections in 1° steps, but `--arc 359` for 360 projections. The script prints the resulting angle step.
- Each file must hold one grey-level image. Multi-page stacks and colour images are rejected.
- Use the raw grey levels. If the TIFFs were converted from FITS, check that the conversion did not rescale them, or flip them vertically, which changes ppy.

#### Rotation angles

For FITS images, the angles are read from the header key `sp2_ry`. Use `--angle-key` for another key:

```bash
pixi run calibrate --path /data/scan01 --proj "ct_*.fits" --angle-key "sample_position_1/sp1_ry" --radius 25 --ball-diameter 2
```

If the key is missing in any of the files, the angles are spread evenly from 0 to `--arc` degrees, with the last projection at `--arc`.

#### Scale from the ball size

SOD scales with the radius of the ball circle. If you trust the ball diameter more than the radius, use it to set the scale:

```bash
pixi run calibrate --path /data/xcal --radius 5 --ball-diameter 1 --scale ball
```

`--radius` is the radius, not the diameter, of the ball circle. The report always lists the radius implied by the ball size, which reveals a wrong radius or ball diameter.

#### Quick test and output folder

Use fewer projections and no bootstrap for a quick test, and write the results to a separate folder:

```bash
pixi run calibrate --path /data/xcal --radius 25 --ball-diameter 2 --step 20 --nboot 0 --outdir /data/results/quicktest
```

#### Ball size on the detector

The size of the ball shadow is estimated from three of the projections. If the balls are not found, set it by hand in pixels:

```bash
pixi run calibrate --path /data/xcal --radius 25 --ball-diameter 2 --ball-px 34
```

#### Downsampled images and small balls

Images with ball shadows below 16 px are interpolated before the detection, so balls down to about 2 px can be used. Multiply the pixel size by the downsampling factor, e.g. 0.139 mm pixels downsampled by 8:

```bash
pixi run calibrate --path /data/scan01_ds08 --proj "ct_*.tif" --dc "dark_*.tif" --ob "flat_*.tif" --pixel-size 1.112 --radius 25 --ball-diameter 2
```

- ppx, ppy and COR are in downsampled pixels. For the original pixels use `(x + 0.5) * factor - 0.5`.
- Avoid `--scale ball` here: the size of such small shadows is only known to about 0.25 px, which is 3 % of SOD for 8 px and 12 % for 2 px shadows. The script warns and includes this in the uncertainty of SOD. With `--scale radius` SOD is not affected.

### All arguments

The calibration takes the following arguments.
```
  -h, --help            show this help message and exit
  --path PATH
  --proj PROJ           projection file pattern (FITS or TIFF)
  --dc DC               dark current file pattern (FITS or TIFF)
  --ob OB               open beam file pattern (FITS or TIFF)
  --step, -N STEP       use every N-th projection
  --pixel-size PIXEL_SIZE
                        detector pixel pitch [mm]
  --pixel-tol PIXEL_TOL
                        1-sigma tolerance of pixel pitch [mm]
  --ball-diameter BALL_DIAMETER
                        [mm]
  --radius RADIUS       ball circle radius around the axis [mm]
  --radius-tol RADIUS_TOL
                        1-sigma tolerance of the radius [mm]
  --ball-px BALL_PX     ball shadow diameter on the detector [px] (default:
                        estimated from three projections)
  --ball-diameter-tol BALL_DIAMETER_TOL
                        1-sigma tolerance of the ball diameter [mm], used with
                        --scale ball
  --radii {per-ball,common}
                        fit one circle radius per ball (mean fixed to R) or
                        one common radius
  --scale {radius,ball}
                        absolute scale from the nominal circle radius or from
                        the ball diameter
  --angle-key ANGLE_KEY
                        header key with rotation angle in degrees
  --arc ARC             angle of the last projection if there is no angle in
                        the header, e.g. TIFF [deg]
  --min-coverage MIN_COVERAGE
                        keep balls seen in at least this fraction of the
                        projections
  --nboot NBOOT         bootstrap repetitions (0 = off)
  --outdir OUTDIR       output directory (default <path>/xcal_results)
  --no-plots
```

### The output

The calibration produces two .json files with the reduced and full geometric calibration.