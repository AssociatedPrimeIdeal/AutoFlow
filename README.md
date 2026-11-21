<div align="center">

<img src="autoflow/ui/assets/autoflow-logo.png" alt="AutoFlow penguin" width="120" height="120">

<h1>AutoFlow</h1>

<p><strong>Automated 4D flow MRI analysis across anatomical regions.</strong></p>

<p>
  <a href="https://github.com/AssociatedPrimeIdeal/AutoFlow/releases"><strong>Windows downloads</strong></a>
  &nbsp;·&nbsp;
  <a href="docs/en/user/changelog.md">Changelog</a>
  &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a>
</p>

</div>

<p align="center">
  <a href="autoflow-workflow.mp4?raw=true">
    <img src="autoflow-workflow.gif" alt="AutoFlow workflow: correction, segmentation, plane metrics, hemodynamics, and quality control" width="880">
  </a>
</p>

AutoFlow brings correction, segmentation, plane metrics, hemodynamics, and quality control into one workflow.
It supports cardiopulmonary, cerebrovascular, carotid, portal venous, and renal artery analysis.
The CLI and GUI **Preprocessing → Segment & BGC** action fill missing segmentation and background correction for complex H5 with the Dataset7020 joint checkpoint. See [segmentation](docs/en/features/segmentation.md).
In the [dual-VENC workflow](docs/en/features/dual-venc.md), AutoFlow fits the two encodings separately, fuses segmentation, and reconstructs DV after optional LV/HV unwrapping.
[Noise removal](docs/en/features/noise-removal.md) offers `magnitude_temporal` and `magnitude_local_velocity`. Basic plane measurements default to the local magnitude/velocity mask at **2.5% global magnitude, 75% local ratio, 2 mm Gaussian sigma and normalized-speed P90 > 0.1**. Right-click **Preprocessing → Noise Removal** to adjust rendering and measurement settings independently; acquired fields and anatomical ROI are preserved.

## Quick start

### Windows

Automatic Windows builds and GitHub Releases are disabled. CI runs Linux regression tests only. Existing packages remain available from [GitHub Releases](https://github.com/AssociatedPrimeIdeal/AutoFlow/releases). Download the complete ZIP or all archive parts with the supplied joiner, extract to a short ASCII path, and double-click `AutoFlow.exe`. See [Windows download instructions](docs/en/user/windows-portable.md) and [local build instructions](docs/en/developer/windows-packaging.md). The package includes the application code and locked Linux segmentation models, without bundled documentation.

### Python

With Python 3.11:

```bash
git clone --recurse-submodules https://github.com/AssociatedPrimeIdeal/AutoFlow.git
cd AutoFlow
pip install -e ".[all]"
autoflow-gui
```


In the GUI, choose **Open case** to load H5 or DICOM and use **Review & Export → View QC Report** to generate and open the full HTML report. Existing H5 masks open in Labeler at their native
resolution. **File > Load DICOM** previews the acquisition headers before a new
conversion or reopens an existing conversion for the same source folder.
After loading H5 or DICOM, choose **Input & QC → Import Segmentation…** to
load an external 3D or 4D mask. Use **Prepare Case**, **Build Centerlines & Planes**,
and **Calculate Metrics** to run the missing or outdated steps in each stage. **Prepare Case** reuses valid segmentation and background correction. Single-step tools and settings are under **Actions**.
See [GUI workflow](docs/en/user/gui.md) and
[segmentation](docs/en/features/segmentation.md).

The [feature inventory](docs/en/developer/feature-inventory.md) lists the product's
entry points and acceptance checks, including visualization and export. Update
the relevant entries in the same change when adding, changing or removing a feature.
