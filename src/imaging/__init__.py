"""Shared image-processing functions for every EE 513 project.

One copy of each measurement, so all projects run the same process. Import the
module you need from any script in the repository:

    from imaging import photon_transfer, slanted_edge
    from imaging.raw import green_plane

Modules
    raw              RAW/JPEG loading, the Bayer green plane, EXIF exposure records
    calibration      checkerboard detection and board geometry for cv2.calibrateCamera
    photon_transfer  pair statistics, the photon-transfer fit, dark current
    slanted_edge     ISO 12233 slanted-edge ESF, LSF, and MTF
    mtf              predicted diffraction and pixel MTF, edge regions on a square target
    color            ColorChecker sampling, white balance, 3x3 matrix fit, Delta E
    exif             ExifTool tag reads and the one-camera assertion
    contact_sheet    letter-size contact sheets from JPEGs or raw files
    report           LaTeX escaping, number formatting, results.json merging
    psu              the course camera simulator, ISP, color transforms, and metrics
    metrics          unclipped MSE / RMSE / PSNR for real characterization
"""
