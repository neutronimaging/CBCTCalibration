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
pixi run calibrate --path <data path> --radius 5 --ball-diameter 1 --scale ball
```

The calibration takes the following arguments.
```
  -h, --help            show this help message and exit
  --path PATH
  --proj PROJ           projection file pattern
  --dc DC               dark current file pattern
  --ob OB               open beam file pattern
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
  --arc ARC             scan arc if no angle in header [deg]
  --min-coverage MIN_COVERAGE
                        keep balls seen in at least this fraction of the
                        projections
  --nboot NBOOT         bootstrap repetitions (0 = off)
  --outdir OUTDIR       output directory (default <path>/xcal_results)
  --no-plots
```

### The output

The calibration produces two .json files with the reduced and full geometric calibration.