<div align="center">

<img src="assets/autoflow-logo.png" alt="AutoFlow penguin" width="120" height="120">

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
4D automatic segmentation uses grouped preprocessing and an isolated persistent model worker; see [segmentation](docs/en/features/segmentation.md#shared-temporal-preprocessing).
For dual-VENC input, the [reconstruction workflow](docs/en/features/dual-venc.md) keeps loading, HV unwrapping and DV synthesis as separate steps.
[Noise removal](docs/en/features/noise-removal.md) offers `magnitude_temporal` and `magnitude_local_velocity`. Basic plane measurements default to the local magnitude/velocity mask at **2.5% global magnitude, 75% local ratio, 2 mm Gaussian sigma and normalized-speed P90 > 0.1**. Right-click **Correction → Noise Removal** to adjust rendering and measurement settings independently; acquired fields and anatomical ROI are preserved.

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


In the GUI, full QC and its HTML report are generated explicitly from **Review QC →
Generate QC / Refresh QC**. Existing H5 masks open in Labeler at their native
resolution. See [GUI workflow](docs/en/user/gui.md) and
[segmentation](docs/en/features/segmentation.md).
