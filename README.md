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
  &nbsp;·&nbsp;
  <a href="https://associatedprimeideal.github.io/autoflow-docs/"><strong>操作手册 · Operating manual</strong></a>
</p>

</div>

<p align="center">
  <a href="autoflow-workflow.mp4?raw=true">
    <img src="autoflow-workflow.gif" alt="AutoFlow workflow: correction, segmentation, plane metrics, hemodynamics, and quality control" width="880">
  </a>
</p>

AutoFlow brings correction, segmentation, plane metrics, hemodynamics, and quality control into one workflow.
It supports cardiopulmonary, cerebrovascular, carotid, portal venous, and renal artery analysis.
The CLI and GUI **Preprocessing → Segment & BGC** action fill missing segmentation and background correction for complex H5 with the Dataset7020 joint checkpoint.
In the dual-VENC workflow, AutoFlow fits the two encodings separately, fuses segmentation, and reconstructs DV after optional LV/HV unwrapping.
Noise removal offers `magnitude_temporal` and `magnitude_local_velocity`. The 3D PC-MRA view defaults to Strong coherence weighting with Medium and Off available. Basic plane measurements default to the local magnitude/velocity mask at **2.5% global magnitude, 75% local ratio, 2 mm Gaussian sigma and normalized-speed P90 > 0.1**. Right-click **Preprocessing → Noise Removal** to adjust rendering and measurement settings independently; acquired fields and anatomical ROI are preserved.

## Quick start

### Windows

After Linux CI passes on a push to `dev`, GitHub Actions builds and verifies the Windows x64 portable package and publishes the next numbered release. Download it from [GitHub Releases](https://github.com/AssociatedPrimeIdeal/AutoFlow/releases). Download the complete ZIP or all archive parts with the supplied joiner, extract to a short ASCII path, and double-click `AutoFlow.exe`. See [Windows download instructions](docs/en/user/windows-portable.md) and [local build instructions](docs/en/developer/windows-packaging.md). The package includes the application code and locked Linux segmentation models, without bundled documentation.

### Python

With Python 3.11 and CUDA 12:

```bash
git clone --recurse-submodules https://github.com/AssociatedPrimeIdeal/AutoFlow.git
cd AutoFlow
pip install -e ".[all,tensorrt]"
autoflow-gui
```


For fresh complex-H5 joint segmentation and background correction, the default is TensorRT FP16 on CUDA. Select TensorRT FP32 or PyTorch in the joint inference settings. For PyTorch-only use, install `.[all]`. For CUDA 13, see [joint model setup](docs/en/features/segmentation.md#cli).

In the GUI, choose **Open case** to load H5 or DICOM and use **Review & Export → View QC Report** to generate and open the full HTML report. Existing H5 masks open in Labeler at their native
resolution. **File > Load DICOM** previews the acquisition headers before a new
conversion or reopens a calibrated conversion for the same source folder. When
reopening an older AutoFlow DICOM conversion through this action, the original
DICOM headers supply the patient coordinates for a sibling `.geometry-v2.h5`.
The old H5 and its annotations remain available.
After loading H5 or DICOM, choose **Input & QC → Import Segmentation…** to
load an external 3D or 4D mask. Use **Prepare Case**, **Build Centerlines & Planes**,
and **Calculate Metrics** to run the missing or outdated steps in each stage. **Prepare Case** reuses valid segmentation and background correction. Single-step tools and settings are under **Actions**.
The [bilingual operating manual](https://associatedprimeideal.github.io/autoflow-docs/) includes an English-first clinical guide with a chaptered thoracic dual-VENC PC-MRA screen recording and a feature reference with algorithms and parameters. Run `python packaging/docs/build_handbook.py --output site/index.html` with the documentation dependencies to build the self-contained offline edition.

The [feature inventory](docs/en/developer/feature-inventory.md) lists the product's
entry points and acceptance checks, including visualization and export. Update
the relevant entries in the same change when adding, changing or removing a feature.
