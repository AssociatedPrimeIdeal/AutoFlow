# AutoFlow 操作手册

第一次处理病例时，依次完成下面五步。界面中的英文按钮名保留原样。先按每一步的正文操作，需要调参数或复核结果时，再展开对应说明。

下列截图与实机录屏来自同一例主动脉多标签 H5。可按五个阶段核对自己的病例。

## 1　打开病例，核对输入 · Input & QC

启动 **AutoFlow.exe** 或运行 `autoflow-gui`。点 **Open case → Load H5** 选择 H5 文件，或点 **Load DICOM** 选择一次采集的 DICOM 目录。载入后从标题栏核对病例和采集组，在底部时间轴核对期相数，再确认体素大小、速度方向、VENC 和 RR。如果手里已有掩膜，点 **Import Segmentation…** 载入它。

[![主动脉 · 载入后核对期相、VENC 和分割。](handbook-images/aorta-input.webp)](handbook-images/aorta-input.webp)

*主动脉 · 载入后核对期相、VENC 和分割。*

<details markdown="1">
<summary>演示病例的采集与分割</summary>

本例有 28 个心动期、9 个非背景标签，体素间距为 2.4 × 2.4 × 2.4 mm。LR、AP、FH 三个方向的 VENC 分别为 75、75、100 cm/s，RR 为 1000 ms。Prepare Case 复用已有分割和背景校正。

</details>

<details markdown="1">
<summary>启动、选择病例与结果目录</summary>

[![主动脉 · 打开 H5 或 DICOM 的起始界面。](handbook-images/aorta-start.webp)](handbook-images/aorta-start.webp)

*主动脉 · 打开 H5 或 DICOM 的起始界面。*

| 控件 | 怎么用 |
| --- | --- |
| **Open H5… / Import DICOM…** | 可从空工作区打开或拖入 H5 文件和 DICOM 目录。多组 H5 按组列出 VENC、时相数和分割；打开后在标题栏核对当前组及双 VENC 模式。 |
| **LV / HV / DV** | 双 VENC H5 中，LV 单独分析低 VENC，HV 单独分析高 VENC，DV 用两套编码重建。在预览里核对两套 VENC。 |
| **Load DICOM** | 选原始 DICOM 目录和 H5 目标。新转换保留患者坐标，可直接重开。若已有旧版转换，重新导入同一目录会生成单独的 .geometry-v2.h5；旧标注仍在原文件。 |
| **Import Segmentation…** | 选与本病例对应的 NIfTI 或 NRRD 掩膜。3D 掩膜供各期共用，4D 掩膜还要匹配期相数。导入后在切片上检查方向、覆盖范围和相位对齐。 |
| **Settings → Results Folder…** | 选择默认结果根目录。在最后一步的导出页可核对当前病例路径。 |
| **File → Clear Workspace / Exit** | 前者清空当前病例以便重新开始，后者退出应用。先完成或取消当前任务和编辑草稿。 |

如需单独核验算法的解析体模，从仓库根目录运行 `python data/scripts/regenerate_all_phantoms.py --output data/phantoms`，选择生成的 H5，按同一套按钮操作。已知管腔和流场可用于核对切面方向、流量和面积。

从源码首次运行，用 Python 3.11，在仓库根目录执行 `pip install -e ".[all]"`，然后运行 `autoflow-gui`。

</details>

<details markdown="1">
<summary>校准方向或数值有误时怎么改</summary>

[![主动脉 · 在校准窗口确认三方向的体素间距与 VENC。](handbook-images/aorta-calibration.webp)](handbook-images/aorta-calibration.webp)

*主动脉 · 在校准窗口确认三方向的体素间距与 VENC。*

在 **Actions → Input Calibration…** 中按 LR（左右）、AP（前后）、FH（足头）核对间距和速度编码。**SpatialOrder** 管体素轴及翻转，**VENCOrder** 管速度分量及正负号。用错误的速度方向生成切面，可能得到反号的流量曲线。**Save for next reload** 暂存设置，**Restore applied values** 恢复上次已应用的数值，**Apply and reload** 才按新标定重载。**Reload Input** 可重新应用输入设置。相位编码的速度换算使用 VENC；已用物理单位保存的速度保留原数值。



**Input Calibration**

| 界面参数 | 位置 | 含义与用法 | 字段 |
| --- | --- | --- | --- |
| Voxel spacing (mm) | Physical calibration | 输入体素沿 LR、AP、FH 三轴的尺寸（mm），影响物理位置、截面积及导数的标尺。 | `resolution` |
| VENC (cm/s) | Physical calibration | 各速度分量的编码速度（cm/s）；换算原始相位时使用。导入已标定速度时保留其物理值。 | `venc` |
| Stored spatial dimensions · SpatialOrder | Source axes / channels | 将存储的三个空间维度映射到患者坐标轴，可分别翻转。 | `spatial_order` |
| Stored velocity channels · VENCOrder | Source axes / channels | 将三个速度通道映射到患者轴并指定正方向。 | `venc_order` |

</details>

<details markdown="1">
<summary>工作区通用按钮与任务状态</summary>

[![主动脉 · Prepare Case 的阶段计划列出待算、复用和跳过的步骤。](handbook-images/aorta-plan.webp)](handbook-images/aorta-plan.webp)

*主动脉 · Prepare Case 的阶段计划列出待算、复用和跳过的步骤。*

| 控件 | 怎么用 |
| --- | --- |
| **阶段主按钮 / 旁边的箭头** | 单击主按钮运行本阶段。顶部状态显示已选步骤数或当前就绪状态；点主按钮的箭头查看每一项的状态或勾选范围。**Run** 要计算，**Reuse** 沿用当前结果，**Skip** 给出跳过原因。 |
| **快捷动作 / Actions** | 本阶段常用动作直接放在上方工具条。窗口变窄时，放不下的动作可从 Actions 找到。右键点击可配置的动作打开该步骤的设置，例如选择去噪方法或调整布面参数。Actions 里的 **Step parameters** 也可打开对应设置。 |
| **Basic / Advanced** | 先在 Basic 选方法；Advanced 显示该方法的细项。灰色或未出现的选项通常依赖所选方法、数据类型或上一步的结果。 |
| **Save / Save and run / Cancel / Restore defaults** | 依次为保存到当前工作区、保存并立即运行、放弃草稿、把所选配置目录的默认值读入草稿。旧结果标为过期时需要重算。 |
| **Rerun Stage** | 显式重跑适用步骤。Prepare Case 仍会复用已有分割和背景校正；要重算背景场，用 **Regenerate BGC…**。 |
| **Cancel**（任务进度窗） | 取消正在进行的工作。看最终状态与错误信息，恢复输入或设置后重试该步；导出前确认使用的是当前结果。 |

</details>

## 2　准备速度场和分割 · Preprocessing

点 **Prepare Case**。先看 **Segment & BGC** 是否补齐分割和背景相位校正，再按需执行相位解缠、DV 重建、去噪和 PC-MRA。完成后选一个血管，在相邻切片和几个心动期检查掩膜是否沿管腔走行。分割缺失或明显错位时，先修正再建中心线。

[![主动脉 · 准备后选择 PC-MRA，检查主动脉及弓上分支。](handbook-images/aorta-preprocessing.webp)](handbook-images/aorta-preprocessing.webp)

*主动脉 · 准备后选择 PC-MRA，检查主动脉及弓上分支。*

<details markdown="1">
<summary>Segment &amp; BGC、重新校正与分割编辑</summary>

[![主动脉 · 分割面板中可选择标签并检查覆盖。](handbook-images/aorta-segmentation.webp)](handbook-images/aorta-segmentation.webp)

*主动脉 · 分割面板中可选择标签并检查覆盖。*

| 按钮 | 操作和结果 |
| --- | --- |
| **Segment & BGC** | 复数 H5 可用 Dataset7020 联合模型分别补齐缺失的分割和校正，已有的有效结果会被复用。普通 mag + flow 或 DICOM 转换输入按可用条件走传统校正，缺掩膜时导入外部分割。 |
| **Regenerate BGC…** | 想重拟合背景场时，打开本项，选择联合模型或可用的 **WRLS + ARTO / MSAC**，再运行。**Exclude segmented vessels** 在拟合时排除分割区域。核对更新后的速度再进行下游计算。 |
| **Edit Segmentation…** | 打开分割面板。已有分割且已安装 Labeler 时还会启动外部编辑器。在 **Labels** 表中选中标签，双击 **Name** 改名，双击 **Color** 或选中色块后按 Enter 打开选色器。用 **Add label…** 新建未占用的 ID，新标签先显示为 0 个体素。用可见性和 Opacity 检查叠加。展开 **Provenance** 查看可用的来源记录。**Import…** 切换到外部掩膜，**Save…** 导出当前掩膜以供复用。 |
| **Save Active Segmentation** | 需要叠回原始图像时，选 NIfTI - active label grid 以保留当前标签网格。选 NIfTI - 1 mm editing grid 将保存重采样掩膜，细小标签可能消失。 |
| **Open in SpatioTemporal Labeler** | 用 PC-MRA 和当前掩膜打开编辑器。按需追加幅度或速度分量，逐期修改标签，保存并回到 AutoFlow 核对活动分割。 |
| **Post-process Segmentation…** | 去除小孤岛。Per-frame 3D 各期分别判断；Cardiac-cycle 4D 看跨期连通分量在单期的最大体积。先预览受影响标签和期相，再应用；0 mm³ 关闭体积清理。 |
| **Apply / Rebuild** | 在分割面板应用当前的清理选项并重建相应分割。掩膜改变后重新检查骨架和测量。 |



**Segment & BGC**

| 界面参数 | 位置 | 含义与用法 | 字段 |
| --- | --- | --- | --- |
| Connected components | Segmentation cleanup | 选择逐帧 3D 连通或跨心动周期 4D 连通；后者按分量的单期最大体积判断。 可选 Per-frame 3D、Cardiac-cycle 4D。 | `transient_island_mode` |
| Maximum island volume (mm³) | Segmentation cleanup | 移除体积严格小于阈值的可清理孤岛，单位 mm³。设 0 关闭。 | `transient_island_max_volume_mm3` |

**Regenerate BGC**

| 界面参数 | 位置 | 含义与用法 | 字段 |
| --- | --- | --- | --- |
| Method | Background correction | 选择重拟合算法。复数数据支持联合模型，传统选项使用静态组织估计背景相位。 可选 WRLS + ARTO、MSAC。 | `bgc_regenerate_method` |
| Exclude segmented vessels | Background correction | 拟合时排除已有分割内的血管，要求活动掩膜。 | `bgc_regenerate_exclude` |
| Fit order | Background correction | 背景相位空间拟合的多项式阶数，升高可描述更弯曲的场。 | `corr_fit_order` |
| MSAC threshold | Background correction | MSAC 判断残差内点的阈值。 | `threshold` |

**模型推理**

| 界面参数 | 位置 | 含义与用法 | 字段 |
| --- | --- | --- | --- |
| Model | Segmentation | 选用与输入和目标解剖相符的已安装分割模型。 | `auto_model` |
| Frames | Segmentation | 预测全部期相，或仅用峰值 PC-MRA 期相。 可选 All phases、Peak PC-MRA frame。 | `auto_prediction_mode` |
| Checkpoint | Segmentation | 选择要加载的模型权重文件。 | `auto_checkpoint` |
| Folds | Segmentation | 指定参与预测的模型折，多折可组合多个预测。 | `auto_folds` |
| Device | Segmentation | 选择推理设备；多 GPU 的数量和编号按当前后端支持填写。 | `auto_device` |
| GPU limit per card (GB) | Segmentation | 每张 GPU 的推理显存预算（GB）。 | `auto_gpu_memory_limit_gb` |
| RAM limit (GB) | Segmentation | 推理作业主机内存预算（GB）。 | `auto_ram_memory_limit_gb` |
| Label map (JSON) | Segmentation | 将模型输出类别映射到工作区解剖标签。 | `auto_label_map` |

**Labeler**

| 界面参数 | 位置 | 含义与用法 | 字段 |
| --- | --- | --- | --- |
| Additional images | Images | 勾选随 PC-MRA 和分割一并提供给 Labeler 的额外图像通道。 可选 Magnitude、Flow X、Flow Y、Flow Z。 | `labeler_extra_features` |

</details>

<details markdown="1">
<summary>Unwrap Phase 与 Dual-VENC Reconstruction</summary>

[![主动脉 · 查看相位解缠设置。](handbook-images/aorta-unwrap.webp)](handbook-images/aorta-unwrap.webp)

*主动脉 · 查看相位解缠设置。*

有速度混叠时，在 **Unwrap Phase** 的设置中选择方法和掩膜，再执行。Laplacian 4D 可调整时间权重，NPRS 有上采样、π unwrap 和自动裁剪选项；学习型方法取决于后端是否已装好。用 **Estimated Wrap Locations、Phase Wrap Count、Unwrapped − Wrapped** 检查改动位置。需要回退时用 **Revert unwrapping**。

选择 DV 输入时，用 **DV target** 指定 LV、HV、Both 或 Off。检查两侧工作速度后点 **Dual-VENC Reconstruction** 生成融合速度；后续 PC-MRA 和定量测量使用这一结果。Ratio 1、Ratio 2 是以低 VENC 为尺度的融合判定窗口调节量。


**Unwrap Phase**

| 界面参数 | 位置 | 含义与用法 | 字段 |
| --- | --- | --- | --- |
| Method | Phase unwrapping | 选择解缠算法，Off 关闭。可选学习型后端依本机安装情况显示。 可选 Off、Laplacian 4D、Graph-cut 3D、NPRS、PUDIP-Flow、GUST-Flow。 | `method` |
| DV target | Phase unwrapping | 双 VENC 时指定参与解缠的编码侧。Off 跳过，LV/HV 只处理该侧，Both 处理两侧。 可选 Off、LV、HV、Both。 | `dv_target` |
| Mask / initialization | Phase unwrapping | 选择解缠区域或初始化来源；全体积、分割等选项取决于输入与当前掩膜。 具体选项随可用掩膜更新。 | `mask_source` |
| Device | Phase unwrapping | 选择算法执行设备；Auto 自动选择可用后端。 可选 Auto、CPU、CUDA。 | `device` |
| Temporal weight | Phase unwrapping | 4D 拉普拉斯解缠中的时间权重，调节时间维相对于空间维的贡献。 | `lap4d_ts` |
| Upsampling factor | Phase unwrapping | NPRS 内部上采样倍率，越大所用计算网格越密。 | `nprs_upsampling_factor` |
| π unwrap | Phase unwrapping | 在 NPRS 中启用 π 解缠选项。 | `nprs_pi_unwrap` |
| Auto crop | Phase unwrapping | 让 NPRS 按有效支持区域自动裁剪计算范围。 | `nprs_auto_crop` |

**Dual-VENC Reconstruction**

| 界面参数 | 位置 | 含义与用法 | 字段 |
| --- | --- | --- | --- |
| Ratio 1 | Dual-VENC Reconstruction | 调节低、高编码速度差触发 ±2 倍低 VENC 补偿的区间宽度。0 使用 1 至 3 倍低 VENC 的基准窗口。 | `dual_venc_ratio1` |
| Ratio 2 | Dual-VENC Reconstruction | 调节触发 ±4 倍低 VENC 补偿的区间宽度。0 使用 3 至 5 倍低 VENC 的基准窗口。 | `dual_venc_ratio2` |

</details>

<details markdown="1">
<summary>Noise Removal 与 Generate PC-MRA</summary>

[![主动脉 · 显示与测量设置可分别调整。](handbook-images/aorta-noise.webp)](handbook-images/aorta-noise.webp)

*主动脉 · 显示与测量设置可分别调整。*

打开 **Noise Removal** 设置。**PC-MRA rendering** 控制显示筛选，**Measurements** 控制基本切面定量的有效采样区。测量页默认启用局部幅度/速度法：全局幅度阈值 2.5%，局部幅度比 0.75，Gaussian σ 2 mm，归一化速度的时间 P90 门限 0.1。改测量设置后重新计算 **Basic Metrics**，同时看解剖面积和有效面积。**Generate PC-MRA** 用当前工作速度生成随期相变化的血管对比图，可在切片 **Content** 中查看。


**Noise Removal**

| 界面参数 | 位置 | 含义与用法 | 字段 |
| --- | --- | --- | --- |
| Enable | PC-MRA rendering | 启用本页的筛选。PC-MRA 页影响显示，Measurements 页影响基本切面的定量采样。 | `enabled` |
| Coherence weighting | PC-MRA rendering | Strong by default. Choose Medium or Off and select **Save and run** to refresh the 3D PC-MRA layer. | `coherence_strength` |
| Method | PC-MRA rendering | magnitude_temporal 结合幅度与速度时域标准差；magnitude_local_velocity 结合局部幅度与归一化速度门限。 可选 Magnitude + temporal speed SD、Global/local magnitude + velocity。 | `method` |
| Magnitude fraction of maximum | PC-MRA rendering | 以时间平均幅度的全局最大值为基准设幅度下限，调低会保留更多低信号体素。 | `magnitude_fraction` |
| Temporal SD fraction of maximum | PC-MRA rendering | 时间速度标准差上限占最大标准差的比例，仅时间幅度法使用。0 关闭此条件。 | `velocity_std_max` |
| Local magnitude ratio | PC-MRA rendering | 局部幅度与邻域参考幅度的比值阈值；低于或等于该比例的体素进入局部剔除判断。 | `local_magnitude_ratio` |
| Gaussian sigma (mm) | PC-MRA rendering | 生成局部参考幅度的高斯核标准差（mm），越大则参考区域越宽。 | `local_sigma_mm` |
| Velocity gate | PC-MRA rendering | 开启后，局部低幅度还须满足速度条件才被额外剔除。 | `velocity_gate_enabled` |
| Speed percentile | PC-MRA rendering | 在心动周期上计算归一化速度的第几个百分位。90 表示 P90。 | `velocity_percentile` |
| Normalized speed threshold | PC-MRA rendering | 局部判定使用的无量纲速度门限；所选速度百分位严格超过该值才满足速度条件。 | `velocity_threshold` |
| Enable | Measurements | 启用本页的筛选。PC-MRA 页影响显示，Measurements 页影响基本切面的定量采样。 | `enabled` |
| Method | Measurements | magnitude_temporal 结合幅度与速度时域标准差；magnitude_local_velocity 结合局部幅度与归一化速度门限。 可选 Magnitude + temporal speed SD、Global/local magnitude + velocity。 | `method` |
| Magnitude fraction of maximum | Measurements | 以时间平均幅度的全局最大值为基准设幅度下限，调低会保留更多低信号体素。 | `magnitude_fraction` |
| Temporal SD fraction of maximum | Measurements | 时间速度标准差上限占最大标准差的比例，仅时间幅度法使用。0 关闭此条件。 | `velocity_std_max` |
| Local magnitude ratio | Measurements | 局部幅度与邻域参考幅度的比值阈值；低于或等于该比例的体素进入局部剔除判断。 | `local_magnitude_ratio` |
| Gaussian sigma (mm) | Measurements | 生成局部参考幅度的高斯核标准差（mm），越大则参考区域越宽。 | `local_sigma_mm` |
| Velocity gate | Measurements | 开启后，局部低幅度还须满足速度条件才被额外剔除。 | `velocity_gate_enabled` |
| Speed percentile | Measurements | 在心动周期上计算归一化速度的第几个百分位。90 表示 P90。 | `velocity_percentile` |
| Normalized speed threshold | Measurements | 局部判定使用的无量纲速度门限；所选速度百分位严格超过该值才满足速度条件。 | `velocity_threshold` |

</details>

<details markdown="1">
<summary>配置文件中的参数与默认值</summary>

<details markdown="1">
<summary>输入、背景校正和双 VENC · loader.json</summary>

配置位置：`configs/loader.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `background_phase_correction.enabled` | bool | `false` | Enable an explicit background-correction stage after loading, before segmentation. Compatible H5 correction caches may be reused unless force_recompute is true. | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_correction.method` | string | `"wrls_arto"` | Correction backend: wrls_arto uses robust weighted regression with automatic rejection; msac uses polynomial sample consensus. | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_correction.corr_fit_order` | int | `3` | 背景相位空间拟合的多项式阶数，升高可描述更弯曲的场。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_correction.threshold` | float | `0.2` | MSAC 判断残差内点的阈值。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_correction.wrls_lambda` | float | `5.0` | WRLS + ARTO 的正则化强度。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_correction.wrls_magnitude_threshold` | float | `0.04` | 参考幅度掩膜阈值，以参考幅度的相对比例表示。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_correction.wrls_mid_fov_fraction` | float | `0.5` | 初始化静态组织范围时，在两个面内方向保留的中央视野比例。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_correction.wrls_mid_slice_fraction` | float | `0.65` | 初始化时沿层方向保留的中央范围比例。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_correction.wrls_arto_iterations` | int | `4` | 排除离群样本并重新拟合的次数。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_correction.wrls_tau` | float | `3.0` | 相对于中央高斯标准差的离群排除宽度。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_correction.wrls_delta` | float | `2.0` | 用于判别侧峰与中央峰分离的最小间隔。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_correction.wrls_central_probability` | float | `0.5` | 将中央高斯分量视为有效背景的最小先验概率。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_correction.wrls_fista_iterations` | int | `5000` | 每轮用 FISTA 求解拟合问题的迭代数。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_correction.wrls_gmm_iterations` | int | `1000` | 每次 ARTO 中拟合高斯混合模型的 EM 最大迭代数。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_correction.dual_venc_ratio1` | float | `0.0` | 调节低、高编码速度差触发 ±2 倍低 VENC 补偿的区间宽度。0 使用 1 至 3 倍低 VENC 的基准窗口。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_correction.dual_venc_ratio2` | float | `0.0` | 调节触发 ±4 倍低 VENC 补偿的区间宽度。0 使用 3 至 5 倍低 VENC 的基准窗口。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_correction.force_recompute` | bool | `false` | 忽略可复用的背景校正缓存，重新拟合。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_correction.write_cache` | bool | `true` | 写出新生成的背景校正供后续复用。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `dicom_backend` | string | `"dicom2h5"` | 选择把 DICOM 序列组装为可分析速度场的转换后端。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `dicom_h5_dir` | string | `""` | 指定 DICOM 转换生成的 H5 保存目录。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `ignore_embedded_segmentation` | bool | `false` | 忽略文件自带分割，以便显式导入或重算掩膜。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |

</details>

<details markdown="1">
<summary>相位解缠 · phase_unwrapping.json</summary>

配置位置：`configs/phase_unwrapping.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `dv_target` | choice | `"hv"` | 双 VENC 时指定参与解缠的编码侧。Off 跳过，LV/HV 只处理该侧，Both 处理两侧。 | `autoflow/core/pipeline.py` |
| `mask_source` | string | `"auto"` | 选择解缠区域或初始化来源；全体积、分割等选项取决于输入与当前掩膜。 | `autoflow/algorithms/phase_unwrapping/backends.py` |
| `device` | string | `"auto"` | 选择算法执行设备；Auto 自动选择可用后端。 | `autoflow/algorithms/phase_unwrapping/backends.py` |
| `tfc` | bool | `true` | Temporal flow consistency option of supported traditional methods; couples recovery across cardiac phases. | `autoflow/algorithms/phase_unwrapping/engine.py` |
| `lap4d_ts` | float | `2.0` | 4D 拉普拉斯解缠中的时间权重，调节时间维相对于空间维的贡献。 | `autoflow/algorithms/phase_unwrapping/laplacian.py` |
| `nprs_upsampling_factor` | int | `2` | NPRS 内部上采样倍率，越大所用计算网格越密。 | `autoflow/algorithms/phase_unwrapping/nprs.py` |
| `nprs_pi_unwrap` | bool | `true` | 在 NPRS 中启用 π 解缠选项。 | `autoflow/algorithms/phase_unwrapping/nprs.py` |
| `nprs_auto_crop` | bool | `true` | 让 NPRS 按有效支持区域自动裁剪计算范围。 | `autoflow/algorithms/phase_unwrapping/nprs.py` |
| `backend_params` | object | `{}` | 传给所选可选解缠后端的参数字典。 | `autoflow/algorithms/phase_unwrapping/_common.py` |
| `write_output` | bool | `true` | 保存解缠输出供检查或复用。 | `autoflow/processing.py` |

</details>

<details markdown="1">
<summary>显示去噪 · noise_removal.json</summary>

配置位置：`configs/noise_removal.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `enabled` | bool | `true` | 启用本页的筛选。PC-MRA 页影响显示，Measurements 页影响基本切面的定量采样。 | `case_types.py`, `core/pipeline.py` |
| `method` | string | `"magnitude_temporal"` | magnitude_temporal 结合幅度与速度时域标准差；magnitude_local_velocity 结合局部幅度与归一化速度门限。 | `algorithms/noise_removal.py` |
| `magnitude_fraction` | float, 0–1 | `0.05` | 以时间平均幅度的全局最大值为基准设幅度下限，调低会保留更多低信号体素。 | `algorithms/noise_removal.py` |
| `velocity_std_max` | float, 0–1 | `0.8` | 时间速度标准差上限占最大标准差的比例，仅时间幅度法使用。0 关闭此条件。 | `algorithms/noise_removal.py` |
| `local_magnitude_ratio` | float, 0–1 | `0.75` | 局部幅度与邻域参考幅度的比值阈值；低于或等于该比例的体素进入局部剔除判断。 | `algorithms/noise_removal.py` |
| `local_sigma_mm` | positive float | `2.0` | 生成局部参考幅度的高斯核标准差（mm），越大则参考区域越宽。 | `algorithms/noise_removal.py` |
| `velocity_gate_enabled` | bool | `true` | 开启后，局部低幅度还须满足速度条件才被额外剔除。 | `algorithms/noise_removal.py` |
| `velocity_percentile` | float, 0–100 | `90.0` | 在心动周期上计算归一化速度的第几个百分位。90 表示 P90。 | `algorithms/noise_removal.py` |
| `velocity_threshold` | nonnegative float | `0.1` | 局部判定使用的无量纲速度门限；所选速度百分位严格超过该值才满足速度条件。 | `algorithms/noise_removal.py` |

</details>

<details markdown="1">
<summary>测量去噪 · measurement_noise.json</summary>

配置位置：`configs/measurement_noise.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `enabled` | bool | `true` | 启用本页的筛选。PC-MRA 页影响显示，Measurements 页影响基本切面的定量采样。 | `case_types.py`, `core/pipeline.py` |
| `method` | string | `"magnitude_local_velocity"` | magnitude_temporal 结合幅度与速度时域标准差；magnitude_local_velocity 结合局部幅度与归一化速度门限。 | `algorithms/noise_removal.py` |
| `magnitude_fraction` | float, 0–1 | `0.025` | 以时间平均幅度的全局最大值为基准设幅度下限，调低会保留更多低信号体素。 | `algorithms/noise_removal.py` |
| `velocity_std_max` | float, 0–1 | `0.8` | 时间速度标准差上限占最大标准差的比例，仅时间幅度法使用。0 关闭此条件。 | `algorithms/noise_removal.py` |
| `local_magnitude_ratio` | float, 0–1 | `0.75` | 局部幅度与邻域参考幅度的比值阈值；低于或等于该比例的体素进入局部剔除判断。 | `algorithms/noise_removal.py` |
| `local_sigma_mm` | positive float | `2.0` | 生成局部参考幅度的高斯核标准差（mm），越大则参考区域越宽。 | `algorithms/noise_removal.py` |
| `velocity_gate_enabled` | bool | `true` | 开启后，局部低幅度还须满足速度条件才被额外剔除。 | `algorithms/noise_removal.py` |
| `velocity_percentile` | float, 0–100 | `90.0` | 在心动周期上计算归一化速度的第几个百分位。90 表示 P90。 | `algorithms/noise_removal.py` |
| `velocity_threshold` | nonnegative float | `0.1` | 局部判定使用的无量纲速度门限；所选速度百分位严格超过该值才满足速度条件。 | `algorithms/noise_removal.py` |

</details>

<details markdown="1">
<summary>分割与模型 · segmentation.json</summary>

配置位置：`configs/segmentation.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `visible` | bool | `true` | Initial visibility of segmentation surfaces in the 3D scene. | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `opacity` | float | `0.35` | 显示不透明度，0 透明，1 完全不透明。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `active_label` | int | `1` | 当前选择的分割标签整数 ID。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `editing_enabled` | bool | `false` | 启用分割编辑的工作区状态。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `tool` | string | `"brush"` | 当前分割编辑工具。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `brush_radius` | int | `3` | 分割画笔的半径，以编辑网格体素计。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `edit_all_timepoints` | bool | `true` | 将编辑范围扩展到所有期相。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `transient_island_mode` | choice | `"3d"` | 选择逐帧 3D 连通或跨心动周期 4D 连通；后者按分量的单期最大体积判断。 | `autoflow/algorithms/segmentation/temporal_cleanup.py` |
| `transient_island_max_volume_mm3` | float | `200.0` | 移除体积严格小于阈值的可清理孤岛，单位 mm³。设 0 关闭。 | `autoflow/algorithms/segmentation/temporal_cleanup.py` |
| `cleanup_4d_components` | bool | `false` | 是否执行跨期连通分量清理。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `cleanup_4d_mode` | string | `"absolute"` | 选择 4D 连通分量保留策略。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `cleanup_4d_min_volume_mm3` | float | `200.0` | 清理 4D 连通分量时使用的最小物理体积（mm³）。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `mode` | string | `"input"` | Segmentation workflow mode: use input, import an external mask, threshold scalar data, or run the automatic backend. | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `input_source` | string | `"original"` | 选择工作区使用的掩膜来源。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `import_path` | string | `""` | 指定外部分割文件的位置。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `threshold_scalar` | string | `"pcmra"` | 指定阈值分割用的强度图，如 PC-MRA。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `threshold_value.mode` | string | `"manual"` | manual uses explicit scalar-range percentages; supported automatic modes choose thresholds from the image. | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `threshold_value.min_percent` | float | `10.0` | 阈值范围的下界百分比。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `threshold_value.max_percent` | float | `100.0` | 阈值范围的上界百分比。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `threshold_keep_largest_cc` | bool | `false` | 从阈值结果保留最大连通区域。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `threshold_min_component_volume_mm3` | float | `200.0` | 从阈值结果排除小于设定体积的分量（mm³）。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `threshold_closing` | bool | `true` | 对阈值掩膜执行闭运算，填补细小间隙。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `threshold_opening` | bool | `false` | 对阈值掩膜执行开运算，去掉小突起。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `auto_backend` | string | `"nnUNet4D"` | 选择自动分割后端；可用性取决于模型与运行环境。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `auto_model` | string | `"auto"` | 选用与输入和目标解剖相符的已安装分割模型。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `auto_checkpoint` | string | `"auto"` | 选择要加载的模型权重文件。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `auto_folds` | string | `"single"` | 指定参与预测的模型折，多折可组合多个预测。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `auto_device` | string | `"auto"` | 选择推理设备；多 GPU 的数量和编号按当前后端支持填写。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `auto_prediction_mode` | string | `"all"` | 预测全部期相，或仅用峰值 PC-MRA 期相。 | `prediction_policy.py; nnunet_grouped.py` |
| `auto_gpu_memory_limit_gb` | float | `24.0` | 每张 GPU 的推理显存预算（GB）。 | `cuda_budget.py; ram_budget.py` |
| `auto_ram_memory_limit_gb` | float | `64.0` | 推理作业主机内存预算（GB）。 | `ram_budget.py; shared_worker.py` |
| `auto_label_map` | string | `""` | 将模型输出类别映射到工作区解剖标签。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `surface_grid_3d` | string | `"native"` | 选择三维分割表面的采样网格，可查看原图或 1 mm 网格。 | `autoflow/algorithms/segmentation/` |
| `force_recompute_auto_cache` | bool | `false` | 放弃可复用的分割缓存，重新预测。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `write_auto_cache` | bool | `true` | 把模型生成的分割写入缓存。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |

</details>

<details markdown="1">
<summary>标签与分组 · labels.json</summary>

配置位置：`configs/labels.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `single_label_group_name` | string | `"single_label"` | 二值分割打开时，为单一血管组使用的名称。 | `autoflow/core/models.py; autoflow/core/pipeline.py` |
| `single_label_browser_color` | string | `"#8eb6c7"` | 二值分割在 Browser 里的组颜色。 | `autoflow/core/models.py; autoflow/core/pipeline.py` |
| `default_group_browser_color` | string | `"#1c7ed6"` | 未指定颜色的血管组在 Browser 里的颜色。 | `autoflow/core/models.py; autoflow/core/pipeline.py` |
| `label_map` | object | 见本步的标签、分组或规则明细 | 解剖名称与掩膜整数 ID 的对应表；0 为背景。 | `autoflow/core/models.py; autoflow/core/pipeline.py` |
| `label_groups` | object | 见本步的标签、分组或规则明细 | 定义共同处理的标签组合、组颜色和局部预处理覆盖项。 | `autoflow/core/models.py; autoflow/core/pipeline.py; autoflow/algorithms/group_contacts.py` |

</details>

</details>
<details markdown="1">
<summary>结构化参数与取值</summary>

<details markdown="1">
<summary>标签编号</summary>

| Name | Type | Shipped ID | Where configured | Effect | Code owner |
| --- | --- | --- | --- | --- | --- |
| `background` | int | 0 | `labels.json: label_map` | Exclude background from vessel groups | `autoflow/core/models.py` |
| `AAO` | int | 1 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `ARCH` | int | 3 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `DAO` | int | 4 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `RBCT` | int | 5 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `CCA` | int | 6 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `LBCT` | int | 7 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `MPA` | int | 2 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `RPA` | int | 8 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `LPA` | int | 9 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `HA` | int | 10 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `SMA` | int | 11 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `LRA` | int | 12 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `RRA` | int | 13 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `PV` | int | 14 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `SMV` | int | 15 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `SV` | int | 16 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `LICA` | int | 17 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `LVA` | int | 18 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `RVA` | int | 19 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `RICA` | int | 20 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `BA` | int | 21 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `LTS` | int | 22 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `SSS` | int | 23 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `RTS` | int | 24 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `StrS` | int | 25 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `LPCA` | int | 26 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `RPCA` | int | 27 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `LMCA` | int | 28 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `RMCA` | int | 29 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `ACA` | int | 30 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `LIJV` | int | 31 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `RIJV` | int | 32 | `labels.json: label_map` | Select voxels with this class ID for group membership | `autoflow/core/models.py` |
| `BCT` | int | 33 | `labels.json: label_map` | Current brachiocephalic trunk class | `autoflow/core/models.py` |
| `LCarotid` | int | 34 | `labels.json: label_map` | Current merged CCA/LICA class | `autoflow/core/models.py` |
| `LSA` | int | 35 | `labels.json: label_map` | Current left subclavian artery class | `autoflow/core/models.py` |
| `LVenousOutflow` | int | 36 | `labels.json: label_map` | Current merged left venous outflow class | `autoflow/core/models.py` |
| `RVenousOutflow` | int | 37 | `labels.json: label_map` | Current merged right venous outflow class | `autoflow/core/models.py` |

</details>

<details markdown="1">
<summary>标签分组</summary>

| Group | Labels | Browser / skeleton colour | Graph colour | Path colour | Plane colour | Preprocessing override |
| --- | --- | --- | --- | --- | --- | --- |
| `aorta_systemic_branches` | AAO, ARCH, DAO, RBCT, CCA, LBCT, BCT, LCarotid, LSA, HA, SMA, LRA, RRA | `#c92a2a` | `#e03131` | `#f76707` | `#ffd43b` | `{"gaussian_enabled":false,"gaussian_sigma":0.5,"dilation_iters":0,"erosion_iters":0,"opening_iters":0,"closing_iters":0}` |
| `pulmonary_arteries` | MPA, RPA, LPA | `#1971c2` | `#1c7ed6` | `#4dabf7` | `#a5d8ff` | `{}` |
| `portal_splenic_venous` | PV, SMV, SV | `#2b8a3e` | `#37b24d` | `#69db7c` | `#b2f2bb` | `{}` |
| `intracranial_anterior_arteries` | LICA, LCarotid, RICA, LMCA, RMCA, ACA | `#862e9c` | `#9c36b5` | `#be4bdb` | `#e599f7` | `{}` |
| `vertebrobasilar_arteries` | LVA, RVA, BA, LPCA, RPCA | `#5f3dc4` | `#7048e8` | `#9775fa` | `#d0bfff` | `{}` |
| `intracranial_veins` | StrS, RTS, SSS, LTS, LVenousOutflow, RVenousOutflow | `#0b7285` | `#1098ad` | `#3bc9db` | `#99e9f2` | `{}` |
| `jugular_veins` | LIJV, RIJV | `#495057` | `#868e96` | `#adb5bd` | `#dee2e6` | `{}` |


| Parameter | Type | Default | Where configured | Effect | Code owner |
| --- | --- | --- | --- | --- | --- |
| `labels` | list[string/int] | group entries above | `labels.label_groups.<name>` | Label names resolve through label_map; integers select class IDs directly | `autoflow/core/models.py` |
| `browser_color` | colour string | default_group_browser_color | same | Default group Browser colour | same |
| `skeleton_color`, `graph_color`, `path_color`, `plane_color` | colour strings | group colour fallback | same | Colour for the corresponding scene object; no numerical effect | same |
| `scene_color` | colour string | browser colour fallback | same | Compatibility group scene colour used when a per-kind colour is absent | same |
| `preprocess` | object | inherit skeleton defaults | same | Per-group preprocessing overrides below | `autoflow/algorithms/preprocess.py` |
| `merge_contacts` | object: target group name → list of label-name/ID pairs | anterior → vertebrobasilar via ipsilateral ICA–PCA and MCA–PCA pairs | `labels.label_groups.<name>` in `labels.json` | Observed contact on the voted 1-mm labels can merge groups. The default independent PCA inlet rules suppress those PCA merges. | `autoflow/algorithms/group_contacts.py`, `autoflow/core/pipeline.py` |
| `preprocess.gaussian_enabled` | bool | inherited | same | Enable Gaussian mask smoothing before extraction | same |
| `preprocess.gaussian_sigma` | float | inherited | same | Gaussian width in voxels | same |
| `preprocess.dilation_iters` | int | inherited | same | Grow foreground by morphological iterations | same |
| `preprocess.erosion_iters` | int | inherited | same | Shrink foreground by morphological iterations | same |
| `preprocess.opening_iters` | int | inherited | same | Remove small foreground projections with opening | same |
| `preprocess.closing_iters` | int | inherited | same | Close small gaps with closing | same |

</details>

<details markdown="1">
<summary>学习型解缠后端</summary>

| Parameter | Type | Adapter default | Where configured | Effect | Code owner |
| --- | --- | --- | --- | --- | --- |
| `pudip.level` | int | 4 | phase_unwrapping.backend_params | DIP network depth | `autoflow/algorithms/phase_unwrapping/pudip.py` |
| `pudip.features` | int | 128 | same | Feature channels in the network | same |
| `pudip.input_depth` | int | 128 | same | Input noise channel count | same |
| `pudip.lr` | float | 0.001 | same | Optimizer learning rate | same |
| `pudip.num_iter` | int | 1000 | same | Maximum training iterations | same |
| `pudip.tv_weights` | four floats | [1,1,1,1] | same | Spatial and temporal total-variation weights | same |
| `pudip.loss_type` | string | l1 | same | Wrapped-gradient loss norm selected by upstream backend | same |
| `pudip.lr_scheduler` | string | cosine | same | Training learning-rate schedule | same |
| `pudip.div_weight` | float | 0 | same | Divergence loss weight | same |
| `pudip.spacing` | three positive floats | [1,1,1] | same | Backend spatial derivative spacing; explicit backend scale, not an automatic replacement of case metadata | same |
| `pudip.reshape_mode` | string | bt_as_channel | same | How component/time dimensions enter the network | same |
| `gust.voxel_spacing` | three positive floats | [1,1,1] | same | Backend spatial derivative scaling | same |
| `gust.num_primitives` | int | 8192 | same | Gaussian primitive count; affects capacity and VRAM | same |
| `gust.num_iter` | int | 1000 | same | Maximum fitting iterations | same |
| `gust.lr` | float | 0.03 | same | Optimizer learning rate | same |
| `gust.seed` | int | 314159 | same | Random initialization seed | same |
| `gust.center_confidence` | XYZ float array | derived mask/confidence | Python backend mapping | Gaussian-centre confidence; GUI pcmra_std support can supply this explicitly | same |

</details>

</details>

## 3　建立中心线和测量切面 · Centerline & Planes

点 **Build Centerlines & Planes**。执行顺序是 **Generate Skeleton → Generate Graph → Generate Planes**。在 Browser 展开目标血管组，沿路径检查分叉，再逐个点选切面。在测量切片上确认切面对准目标血管、法向合理、轮廓包住该期的管腔。修完几何后再计算指标。

[![主动脉 · 沿同一病例的中心线检查测量切面。](handbook-images/aorta-geometry.webp)](handbook-images/aorta-geometry.webp)

*主动脉 · 沿同一病例的中心线检查测量切面。*

<details markdown="1">
<summary>骨架、图和中心线怎样检查与修改</summary>

[![主动脉 · 骨架设置。](handbook-images/aorta-skeleton-settings.webp)](handbook-images/aorta-skeleton-settings.webp)

*主动脉 · 骨架设置。*

[![主动脉 · 血管图的连接与清理选项。](handbook-images/aorta-graph-settings.webp)](handbook-images/aorta-graph-settings.webp)

*主动脉 · 血管图的连接与清理选项。*

**Generate Skeleton** 从活动分割提取骨架。**Generate Graph** 连接骨架点，得到分支和路径。小血管消失时，先检查分割，再看连通分量阈值、末端边数和环路清理。骨架拓扑在 1 mm 网格上处理，定量时仍使用采集空间。

选中血管组后用 **Edit Skeleton** 修点，或用 **Edit Graph** 修连接。单击选点，Shift+单击增减选择，Shift+拖动空白处框选，拖已选节点移动。深度难以确定时用 **Move to slice cursor**。双击边选择到分叉为止的一段；**Connect** 后依次点两个节点连边，选中边按 Delete 断开。**Undo/Redo** 回退或恢复，**Done** 提交并重建依赖几何，**Cancel** 放弃整份草稿。之后检查自动切面是否跟随了新路径。


**Generate Skeleton**

| 界面参数 | 位置 | 含义与用法 | 字段 |
| --- | --- | --- | --- |
| Remove small components | Basic | 开启后按连通分量的体积规则保留血管。 | `remove_small_cc` |
| Skeleton spacing (mm) | Advanced | 骨架拓扑网格的体素间距（mm）；当前界面固定为 1。 | `geometry_spacing_mm` |
| 3D segmentation surface | Advanced | 选择三维分割表面的采样网格，可查看原图或 1 mm 网格。 可选 Image resolution、1 mm。 | `surface_grid_3d` |
| Component filter | Advanced | 选择绝对体积、相对体积、两者组合或只保留最大连通分量。 可选 hybrid、absolute、relative、largest。 | `cc_filter_mode` |
| Minimum volume (mm³) | Advanced | 绝对体积筛选使用的最小连通分量体积（mm³）。 | `min_cc_volume_mm3` |
| Relative minimum ratio | Advanced | 相对于最大分量的最小体积比例。 | `cc_rel_min_ratio` |
| Closing | Advanced | 执行形态学闭运算以连接小间隙；检查邻近血管会否被接在一起。 | `do_closing` |
| Opening | Advanced | 执行形态学开运算去除细小突起；检查细血管是否保留。 | `do_opening` |
| Gaussian smoothing | Advanced | 在生成骨架前对掩膜启用高斯平滑。 | `gaussian_enabled` |
| Gaussian σ (vox) | Advanced | 高斯平滑标准差，以当前网格体素为单位。 | `gaussian_sigma` |

**Generate Graph**

| 界面参数 | 位置 | 含义与用法 | 字段 |
| --- | --- | --- | --- |
| Flow C threshold (delete paths below) | Basic | 环路候选路径的 Flow-C 一致性门限，低于门限的候选可被删除。 | `cycle_flow_threshold` |
| Protect components and label coverage | Basic | 清环时保护连通性及标签覆盖。 | `cycle_preserve_connectivity` |
| Skeleton graph connectivity | Advanced | 6 只连接共享面的体素；26 还连接共享边或角的体素。 可选 6 — face neighbors、26 — face, edge and corner neighbors。 | `graph_connectivity` |
| Simplify compact junction clusters | Advanced | 把符合条件的紧密分叉簇简化，减少局部冗余小环。 | `junction_cluster_enabled` |
| Optional cluster extent per axis (voxels; 0 = unlimited) | Advanced | 可简化簇沿各轴允许的最大跨度（体素），0 取消此上限。 | `junction_cluster_max_extent_voxels` |
| Minimum cluster cycle rank | Advanced | 触发分叉簇简化所需的最小独立环数。 | `junction_cluster_min_cycle_rank` |
| Minimum terminal edge count | Advanced | 末端小分支的边数门限；调大之前检查需要保留的短分支。 | `min_edge_points` |

</details>

<details markdown="1">
<summary>自动布面、自定义规则和复用其他病例的坐标</summary>

[![主动脉 · 按标签布面的设置入口。](handbook-images/aorta-planes-settings.webp)](handbook-images/aorta-planes-settings.webp)

*主动脉 · 按标签布面的设置入口。*

在 **Generate Planes** 设置中，按标签布面选 **By label**。**Defaults** 恢复默认规则，**Edit** 按血管编辑，**Load… / Save…** 读取或保存方案。按规则选择血管、锚点、方向及沿路径的距离或比例；**Add placement** 新添位置，**Remove selected** 移除所选项。检查预览的切面数再保存。**Scope** 选择逐连通分量或整条标签求解；**Flow endpoint** 指定参考入口或出口，**Connection fallback** 指定缺失连接时采用的处理方式。在 Filters and smoothing 里选 **Inherit** 沿用全局设置。缺少所需连接时在 QC 查看该血管的原因。

若只要给一条路径增加一组切面，右键该路径选 **Generate Planes…**，设 Plane count。展开 **Advanced Parameters**，用 Start margin / End margin（mm）留出两端；Even spacing 自动等分，Fixed spacing 使用输入间距。看预览后点 **Generate**。

按血管布面时，在表中点 **Edit…** 编辑相应血管的起点和位置，少用的范围、端点和过滤选项可在 **Advanced** 展开。 同一血管可添加多条布面记录。例如 PV 可保留 20%、50%、80% 的百分比规则，再点 **Add placement**，选择同一主干和 **Fixed spacing**，填 **Planes = 2**、**Distance (mm) = 5**。一次运行请求五个切面，固定间距的两个从起点沿血管量 5 mm 和 10 mm。重复或越界位置会记录在 QC 中。

在目标病例中右键 **Place planes**，在 **Placement method** 里选 **From coordinate file**，然后选择坐标 JSON。**World (mm)** 用于已配准的采集，**Local (mm)** 用于局部几何一致但原点不同的采集，**Relative centerline** 按对应中心线上的相对位置映射。点 **Save and run** 替换当前切面，并用目标病例的分割和速度场计算基础指标。完成后，在 **Review & Export → View QC Report** 查看面积、流量和速度。切面没有有效 ROI 时，检查坐标映射和分割，或在目标病例画轮廓后点 **Apply**。要恢复自动布面，切回相应的布面方式即可。

重开同一采集时，AutoFlow 会从病例结果目录恢复已提交的切面、手绘轮廓和中心线链接，并按当前载入的流速重算基础测量。要恢复旧版的 `planes.json`，在 **Coordinates** 选 **Restore saved results (same case)**。要在另一病例重新布面，选 World、Local 或 Relative centerline。


**Generate Planes**

| 界面参数 | 位置 | 含义与用法 | 字段 |
| --- | --- | --- | --- |
| Placement method | Basic | 选择按标签或路径规则自动布面，或选 From coordinate file 复用已保存的位置和法向。 | `plane_mode` / `positions_file` |
| Plane positions file | Basic | 选用 From coordinate file 时，在此选择切面坐标 JSON。 | `positions_file` |
| Coordinates | Basic | 选择世界坐标、局部坐标或目标中心线上的相对位置映射。 可选 World (mm)、Local (mm)、Relative centerline。 | `import_mode` |
| Plane config | Basic | 选择包含完整标签布面规则的方案文件。 | `label_rules_file` |
| Per-label measurements | Basic | 为各血管选锚点、路径、距离或比例与数量；用编辑窗口核对生成位置。 | `label_rules` |
| Plane count (-1 = all) | Basic | 路径上请求的切面数量；支持的模式中 −1 表示使用所有可用位置。 | `plane_count` |
| Anchor | Basic | 放置切面的起算位置，可选路径起点、中点、终点或分叉。 可选 Start、Center、End、Junction。 | `anchor` |
| Direction | Basic | 从锚点朝路径起点、终点或两侧放置。 可选 Toward start、Toward end、Both sides。 | `direction` |
| Spacing | Basic | 间隔按实际距离或可用路径长度的比例表示。 可选 Fraction of path、Distance (mm)。 | `spacing_mode` |
| Spacing ratio | Basic | 相邻位置间隔占可用路径长度的比例。 | `spacing_ratio` |
| Spacing (mm) | Basic | 相邻切面沿路径的距离（mm）。 | `cross_section_distance` |
| Junction offset (mm) | Basic | 从参考分叉沿目标路径移动的距离（mm）。 | `anchor_offset_mm` |
| Start distance (mm) | Basic | 从路径起始端裁去的距离（mm）。 | `start_distance` |
| End distance (mm) | Basic | 从路径末端裁去的距离（mm）。 | `end_distance` |
| Segmentation filter | Advanced | 要求布面位置具有相容的分割支持。 | `segmentation_filter` |
| Warn on FOV boundary contact | Advanced | 当管腔轮廓接触采集视野边界时提示检查截断。 | `fov_boundary_filter` |
| FOV contact warning threshold | Advanced | 外轮廓接触视野边缘的比例达到此值时发出警告；按可见 ROI 计算。 | `fov_boundary_max_fraction` |
| Path smoothing | Advanced | 选择局部半径自适应平滑、传统 Savitzky–Golay 或关闭。 可选 Radius adaptive (default)、Savitzky-Golay (legacy)、None。 | `smoothing_method` |
| Half-window / lumen radius | Advanced | 平滑半窗口用局部管腔半径的倍数表示。 | `smoothing_radius_factor` |
| Maximum displacement / radius | Advanced | 拟合点允许移动的最大距离占局部半径的比例。 | `smoothing_max_displacement_ratio` |
| Physical sample spacing (mm) | Advanced | 拟合前中心线按弧长重新采样的间距（mm）。 | `smoothing_sample_step_mm` |
| Radius smoothing scale (mm) | Advanced | 沿路径平滑局部半径的高斯标准差（mm）。 | `smoothing_radius_sigma_mm` |
| Fit backend | Advanced | 选择中心线拟合的 CPU、GPU 或自动策略。 可选 Auto (CPU for paths)、CPU、GPU with CPU fallback。 | `smoothing_backend` |
| Legacy SG window | Advanced | 路径 Savitzky–Golay 平滑窗口的采样点数。 | `smoothing_window` |
| Legacy SG order | Advanced | 路径平滑多项式阶数，应小于窗口长度。 | `smoothing_polyorder` |
| Path interpolation factor | Advanced | 几何处理前沿路径插值的倍率。 | `inter_time` |

</details>

<details markdown="1">
<summary>手工放置切面、移动、旋转和改测量方向</summary>

[![主动脉 · 解锁后的切面编辑器，右侧可输入中心和法向。](handbook-images/aorta-plane-edit.webp)](handbook-images/aorta-plane-edit.webp)

*主动脉 · 解锁后的切面编辑器，右侧可输入中心和法向。*

| 控件 | 怎么用 |
| --- | --- |
| **Add Plane** | 在光标位置、指定物理坐标、选中路径上或距已有切面一定距离处放置切面。检查中心、法向和路径归属；手工切面需补上测量轮廓。 |
| **Edit plane** | 在右侧解锁选中切面，拖青色中心平移，拖下方视图的橙色端点旋转。**Along path / Move freely** 切换沿中心线或自由移动；也可在 **Center LR / AP / FH (mm)** 输入中心，在 **Normal LR / AP / FH** 输入非零法向。**Locked to path** 约束路径弧长位置。在 2D View 看实时流量，在右栏查看其他测量和拖动提示，当前时相看底部时间轴。观察测量切片是否垂直于血管。**Snap to centerline** 吸附中心线，**Reset draft** 重置此次草稿。 |
| **Flip normal** | 反转切面正方向。比较前向、反向和净流量前，先确定不同切面的正向约定一致。 |
| **Apply / Cancel / Esc** | Apply 提交修改，Cancel 放弃切面草稿。**Undo / Redo** 可回退或恢复编辑；**Cancel plane calculation** 用于停止正在运行的切面计算。 |
| Browser 中重命名、删除或多选 | 选中对应对象再执行。重命名便于在曲线和报告中追踪；删除前核对所选范围。 |

</details>

<details markdown="1">
<summary>Edit contour：逐期描画、跟踪和提交 ROI</summary>

[![主动脉 · 在测量切片上检查轮廓，在右侧选择工具和期相范围。](handbook-images/aorta-contour.webp)](handbook-images/aorta-contour.webp)

*主动脉 · 在测量切片上检查轮廓，在右侧选择工具和期相范围。*

选中切面，第一幅测量切片显示真实切面及定量 ROI，其余两幅用于定位。编辑时拖动任一切片的青色中心可移动切面。从主测量切片的中心手柄以外按住左键拖动可画轮廓。**Contour tools** 选择其他描画工具，**Adjust plane** 展开中心、法向和沿中心线的位置。**Freehand** 按住拖动绘制闭环，或用一笔修改旧边界；**Spline** 依次点击锚点；**Livewire** 沿图像边缘跟踪，点击固定节点。缩放检查轮廓是否跨入相邻血管。

**Undo / Redo** 调整本次编辑，**Reset contour** 重置轮廓。**All phases** 默认选中，同一轮廓会复制到各期。只改一帧时选 **Current phase**，**Track phases** 依据图像跟踪位置和面积变化。跟踪后逐期检查，手工期相和低置信度帧需留意。在主窗口点右侧 **Apply**，把轮廓与切面修改一起提交；用 **Cancel / Esc** 放弃草稿。提交后等该切面的测量更新。

</details>

<details markdown="1">
<summary>配置文件中的参数与默认值</summary>

<details markdown="1">
<summary>骨架与图 · skeleton.json</summary>

配置位置：`configs/skeleton.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `geometry_spacing_mm` | deprecated float; effective value fixed | `1.0` | 骨架拓扑网格的体素间距（mm）；当前界面固定为 1。 | `autoflow/algorithms/geometry_grid.py; autoflow/core/pipeline.py` |
| `remove_small_cc` | bool | `true` | 开启后按连通分量的体积规则保留血管。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |
| `special_merge_radius_mm` | float | `1.5` | 特殊接触标签在骨架合并时使用的物理邻域半径（mm）。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |
| `special_contact_labels` | list | `["BCT","LCarotid","LSA","HA","SMA","LRA","RRA"]` | 使用特殊接触处理的解剖标签名单。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |
| `min_cc_volume_mm3` | float | `200.0` | 绝对体积筛选使用的最小连通分量体积（mm³）。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |
| `cc_filter_mode` | string | `"absolute"` | 选择绝对体积、相对体积、两者组合或只保留最大连通分量。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |
| `cc_rel_min_ratio` | float | `0.1` | 相对于最大分量的最小体积比例。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |
| `min_edge_points` | int | `10` | 末端小分支的边数门限；调大之前检查需要保留的短分支。 | `autoflow/algorithms/graph.py` |
| `graph_connectivity` | int enum: 6, 26 | `26` | 6 只连接共享面的体素；26 还连接共享边或角的体素。 | `autoflow/algorithms/graph.py; autoflow/core/pipeline.py` |
| `cycle_flow_threshold` | float | `0.25` | 环路候选路径的 Flow-C 一致性门限，低于门限的候选可被删除。 | `autoflow/algorithms/graph_cycles.py` |
| `cycle_preserve_connectivity` | bool | `true` | 清环时保护连通性及标签覆盖。 | `autoflow/algorithms/graph.py` |
| `loop_path_cleanup_enabled` | bool | `true` | 对候选环路路径启用额外的清理。 | `autoflow/algorithms/graph.py` |
| `loop_path_excluded_labels` | array | `[]` | Anatomical label names to exempt from whole-path loop cleanup. | `autoflow/algorithms/graph_loop_paths.py` |
| `loop_path_flow_threshold` | float | `0.6` | 环路路径清理的流动一致性阈值。 | `autoflow/algorithms/graph.py` |
| `loop_path_preserve_label_contacts` | bool | `false` | 清理环路路径时保护标签间的接触关系。 | `autoflow/algorithms/graph.py` |
| `junction_cluster_enabled` | bool | `true` | 把符合条件的紧密分叉簇简化，减少局部冗余小环。 | `autoflow/algorithms/graph_junctions.py` |
| `junction_cluster_max_extent_voxels` | float | `0.0` | 可简化簇沿各轴允许的最大跨度（体素），0 取消此上限。 | `autoflow/algorithms/graph_junctions.py` |
| `junction_cluster_min_cycle_rank` | int | `2` | 触发分叉簇简化所需的最小独立环数。 | `autoflow/algorithms/graph_junctions.py` |
| `do_closing` | bool | `false` | 执行形态学闭运算以连接小间隙；检查邻近血管会否被接在一起。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |
| `do_opening` | bool | `false` | 执行形态学开运算去除细小突起；检查细血管是否保留。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |
| `gaussian_sigma` | float | `0.5` | 高斯平滑标准差，以当前网格体素为单位。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |
| `gaussian_enabled` | bool | `false` | 在生成骨架前对掩膜启用高斯平滑。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |
| `dilation_iters` | int | `0` | 掩膜膨胀次数。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |
| `erosion_iters` | int | `0` | 掩膜腐蚀次数。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |
| `opening_iters` | int | `0` | 形态学开运算迭代次数。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |
| `closing_iters` | int | `0` | 形态学闭运算迭代次数。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |

</details>

<details markdown="1">
<summary>中心线与切面 · planes.json</summary>

配置位置：`configs/planes.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `positions_file` | path string | `""` | 指向已有切面坐标 JSON，留空启用自动布面。 | `autoflow/config.py; autoflow/core/pipeline.py; autoflow/ui/action_settings.py` |
| `import_mode` | enum | `"world"` | 选择世界坐标、局部坐标或目标中心线上的相对位置映射。 | `autoflow/plane_io.py` |
| `plane_mode` | string | `"by_label"` | 按标签方案布面或沿路径按指定数目、间距与锚点生成。 | `autoflow/algorithms/planes.py` |
| `label_rules` | object | 见本步的标签、分组或规则明细 | 为各血管选锚点、路径、距离或比例与数量；用编辑窗口核对生成位置。 | `autoflow/plane_rules.py; autoflow/algorithms/label_connections.py; autoflow/algorithms/landmark_planes.py` |
| `label_rules_file` | path string | `"/nas-data/ryy_rawdata/gitrepo/autoflow_git/configs/plane_plans/default.json"` | 选择包含完整标签布面规则的方案文件。 | `autoflow/config.py; autoflow/plane_rules.py` |
| `plane_count` | int | `3` | 路径上请求的切面数量；支持的模式中 −1 表示使用所有可用位置。 | `autoflow/algorithms/planes.py` |
| `cross_section_distance` | float | `5.0` | 相邻切面沿路径的距离（mm）。 | `autoflow/algorithms/planes.py` |
| `start_distance` | float | `0.0` | 从路径起始端裁去的距离（mm）。 | `autoflow/algorithms/planes.py` |
| `end_distance` | float | `0.0` | 从路径末端裁去的距离（mm）。 | `autoflow/algorithms/planes.py` |
| `anchor` | string | `"center"` | 放置切面的起算位置，可选路径起点、中点、终点或分叉。 | `autoflow/algorithms/planes.py` |
| `anchor_offset_mm` | float | `5.0` | 从参考分叉沿目标路径移动的距离（mm）。 | `autoflow/algorithms/planes.py` |
| `direction` | string | `"both"` | 从锚点朝路径起点、终点或两侧放置。 | `autoflow/algorithms/planes.py` |
| `spacing_mode` | string | `"fraction"` | 间隔按实际距离或可用路径长度的比例表示。 | `autoflow/algorithms/planes.py` |
| `spacing_ratio` | float | `0.25` | 相邻位置间隔占可用路径长度的比例。 | `autoflow/algorithms/planes.py` |
| `segmentation_filter` | bool | `true` | 要求布面位置具有相容的分割支持。 | `autoflow/algorithms/planes.py` |
| `fov_boundary_filter` | bool | `true` | 当管腔轮廓接触采集视野边界时提示检查截断。 | `autoflow/algorithms/metrics/fov.py; autoflow/algorithms/metrics/sampling.py` |
| `fov_boundary_max_fraction` | float | `0.25` | 外轮廓接触视野边缘的比例达到此值时发出警告；按可见 ROI 计算。 | `autoflow/algorithms/metrics/fov.py` |
| `smoothing_method` | string | `"radius_adaptive"` | 选择局部半径自适应平滑、传统 Savitzky–Golay 或关闭。 | `autoflow/algorithms/path_smoothing.py` |
| `smoothing_radius_factor` | float | `2.0` | 平滑半窗口用局部管腔半径的倍数表示。 | `autoflow/algorithms/path_smoothing.py` |
| `smoothing_max_displacement_ratio` | float | `0.15` | 拟合点允许移动的最大距离占局部半径的比例。 | `autoflow/algorithms/path_smoothing.py` |
| `smoothing_sample_step_mm` | float | `0.5` | 拟合前中心线按弧长重新采样的间距（mm）。 | `autoflow/algorithms/path_smoothing.py` |
| `smoothing_radius_sigma_mm` | float | `3.0` | 沿路径平滑局部半径的高斯标准差（mm）。 | `autoflow/algorithms/path_smoothing.py` |
| `smoothing_backend` | string | `"auto"` | 选择中心线拟合的 CPU、GPU 或自动策略。 | `autoflow/algorithms/path_smoothing.py` |
| `smoothing_window` | int | `15` | 路径 Savitzky–Golay 平滑窗口的采样点数。 | `autoflow/algorithms/planes.py` |
| `smoothing_polyorder` | int | `2` | 路径平滑多项式阶数，应小于窗口长度。 | `autoflow/algorithms/planes.py` |
| `inter_time` | int | `10` | 几何处理前沿路径插值的倍率。 | `autoflow/algorithms/planes.py` |
| `render.plane_size_mm` | float | `24.0` | 切面外框的显示尺寸（mm）。编辑时，当前切面的 3D 外框临时放大至 1.5 倍。测量区域按切面轮廓计算。 | `autoflow/ui/viewer.py` |
| `render.outline_style` | string | `"ring"` | 切面标记的外框形状。 | `autoflow/algorithms/planes.py` |
| `render.material` | enum | `"glass"` | 切面标记的材质样式，改变三维外观。 | `ui/plane_materials.py` |
| `render.fit_lumen` | bool | `false` | 让显示标记按管腔范围调整大小。 | `autoflow/algorithms/planes.py` |
| `render.selected_only` | bool | `false` | 只显示所选切面的标记。 | `autoflow/config.py; autoflow/ui/viewer.py` |
| `render.default.plane_color` | string | `"yellow"` | 切面标记的颜色。 | `autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.default.plane_opacity` | float | `0.75` | 切面显示的不透明度（0–1）。 | `autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.groups.single_label.plane_color` | string | `"#75acb2"` | 切面标记的颜色。 | `autoflow/algorithms/planes.py` |
| `render.groups.single_label.plane_opacity` | float | `0.75` | 切面显示的不透明度（0–1）。 | `autoflow/algorithms/planes.py` |
| `render.groups.aorta_systemic_branches.plane_color` | string | `"#ffd43b"` | 切面标记的颜色。 | `autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.groups.aorta_systemic_branches.plane_opacity` | float | `0.75` | 切面显示的不透明度（0–1）。 | `autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.groups.pulmonary_arteries.plane_color` | string | `"#a5d8ff"` | 切面标记的颜色。 | `autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.groups.pulmonary_arteries.plane_opacity` | float | `0.75` | 切面显示的不透明度（0–1）。 | `autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.groups.portal_splenic_venous.plane_color` | string | `"#b2f2bb"` | 切面标记的颜色。 | `autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.groups.portal_splenic_venous.plane_opacity` | float | `0.75` | 切面显示的不透明度（0–1）。 | `autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.groups.intracranial_anterior_arteries.plane_color` | string | `"#e599f7"` | 切面标记的颜色。 | `autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.groups.intracranial_anterior_arteries.plane_opacity` | float | `0.75` | 切面显示的不透明度（0–1）。 | `autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.groups.vertebrobasilar_arteries.plane_color` | string | `"#d0bfff"` | 切面标记的颜色。 | `autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.groups.vertebrobasilar_arteries.plane_opacity` | float | `0.75` | 切面显示的不透明度（0–1）。 | `autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.groups.intracranial_veins.plane_color` | string | `"#99e9f2"` | 切面标记的颜色。 | `autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.groups.intracranial_veins.plane_opacity` | float | `0.75` | 切面显示的不透明度（0–1）。 | `autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.groups.jugular_veins.plane_color` | string | `"#dee2e6"` | 切面标记的颜色。 | `autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.groups.jugular_veins.plane_opacity` | float | `0.75` | 切面显示的不透明度（0–1）。 | `autoflow/ui/viewer.py; autoflow/rendering/videos.py` |

</details>

</details>
<details markdown="1">
<summary>结构化参数与取值</summary>

<details markdown="1">
<summary>自定义布面规则字段</summary>

| Parameter | Type | Default | Where configured | Effect | Code owner |
| --- | --- | --- | --- | --- | --- |
| `label_rules_file` | path string | `plane_plans/default.json` in shipped module; empty built-in fallback | `planes.json`; workspace field of the same name | Relative paths resolve against the module directory; the file supplies the complete list; do not combine with inline label_rules in the same module | `autoflow/config.py` |
| `plane_config` / `--plane-config` | path string | empty: use the module's list | API / CLI; GUI Plane config file | Standalone complete list; CLI/API relative paths resolve against the working directory | `autoflow/api.py; autoflow/cli.py` |
| `label_rules` / `plane_label_rules` | object | module's selected list; API null inherits it | JSON / API; GUI per-label table | Names resolve through labels.label_map, or use positive numeric IDs as string keys. Explicit API mappings are complete; omitted labels are disabled | `autoflow/plane_rules.py` |
| `<label>.plane_count` | int | selected plan position count | JSON / GUI | 0 disables; count must match declared positions; each resolved arm receives them | `autoflow/plane_rules.py` |
| `<label>.plane_mode` | enum | `landmark` in shipped plans | detailed JSON / GUI Mode | Execute connection/path placements; explicitly saved old global-layout plans remain compatible | `autoflow/algorithms/landmark_planes.py` |
| `<label>.placements` | non-empty array | label-specific shipped list | JSON / GUI structured Edit dialog | Declared connection/path and position specifications | `autoflow/plane_rules.py` |
| `placements[].anchor` | enum | required | same | label_branch, label_reference_branch, flow_inlet_branch, flow_outlet_branch, portal_inlet (SMV/SV) and portal_common_trunk (PV); saved portal_branch, multi-branch label_trunk, label_reference; legacy label_connections, label_longest, label_level, label_terminal and named anchors pulmonary_split, portal_confluence, pv_first_split, portal_trunk, vertebral_confluence, pca_split, left_carotid_split, right_carotid_split, sinus_confluence, aortic_origin, arch_route remain supported | `autoflow/algorithms/landmark_planes.py` |
| `placements[].position` | enum | required | same | near, fractions, random, after_start, before_end or fixed_spacing. Random draws one position after resolving the branch; it preserves the anatomical anchor and branch-selection policy. Start/end offsets require a path-property anchor and reliable flow orientation | `autoflow/plane_rules.py`, `autoflow/algorithms/landmark_planes.py` |
| `placements[].offset_mm` | nonnegative finite float | 5 | same | near-boundary offset inside the target label; configurable engineering distance | same |
| `placements[].count` / `placements[].spacing_mm` | positive integer / positive mm | required for fixed_spacing | Plane plan JSON, GUI Fixed spacing | Place at 1×, 2×, … count× spacing along the resolved interval | `autoflow/plane_rules.py`, `autoflow/algorithms/landmark_planes.py` |
| `placements[].fractions` | non-empty array of finite floats in (0,1) | required for fractions | same | Positions within the selected label-clipped branch; stop at its first fork | same |
| `placements[].fraction_range` | two finite floats | `[0.1, 0.9]` for random | JSON, GUI Positions / range (%) | Lower and upper sampling bounds. Require `0 < lower < upper < 1` and `position=random`. A random placement declares one plane | `autoflow/plane_rules.py`, `autoflow/algorithms/landmark_planes.py` |
| `placements[].fraction_reference` | optional enum | unset | JSON / GUI Position | `flow_start` or `flow_end`, only with fractions or random on branch, saved route or legacy label-level, terminal or longest anchors; measures each fraction from that flow reference and requires reliable direction | `autoflow/plane_rules.py`, `autoflow/algorithms/landmark_planes.py` |
| `placements[].level` | positive int | 1 | same | One-based label-local path level for label_level | same |
| `placements[].scope` | enum | component for explicit plans; shipped path-property rules use label | JSON / GUI Scope | component selects per physical component; label selects over the whole target label | `autoflow/algorithms/landmark_planes.py` |
| `placements[].path_selection` | enum | longest for supported individual branches; unique for inlet branches; longest for referenced branches; all for independent renal/ACA origins | JSON / GUI Candidate choice | Branch anchors select one branch and test ambiguity; saved route anchors may concatenate paths; legacy unique requires one path; longest chooses the longest target-label interval and omits exact ties; all measures each matching path. Applied independently per physical component. label_longest always uses longest interval | `autoflow/algorithms/landmark_planes.py` |
| `placements[].fallback`, `when_connected_to`, `otherwise_level` | unsupported | absent | existing plans | Rejected; choose one explicit anchor and level | `autoflow/plane_rules.py` |


| `<label>.spacing_ratio` | float, (0,1] | 1/3 for count 2; 0.3 otherwise | detailed rule / GUI Spacing ratio or Parameters | Fractional spacing for fixed_step; positions outside the trimmed interval are omitted | `autoflow/algorithms/planes.py` |
| `<label>.spacing_mode` | enum | `fraction` | detailed JSON / GUI Parameters | `fraction` or `distance` for fixed_step | `autoflow/algorithms/planes.py` |
| `<label>.cross_section_distance` | positive float, mm | 5 | same | Physical spacing for distance, anchored_offset, or fixed_step with distance spacing | same |
| `<label>.anchor` | enum | `center` | same | start, center, end, or junction for fixed_step; fallback endpoint for anchored_offset | same |
| `<label>.direction` | enum | `both` | same | toward_start, toward_end, or both for fixed_step | same |
| `<label>.anchor_offset_mm` | nonnegative float, mm | 5 | same | Distance from the junction in anchored_offset, matching the existing global mode | same |
| `<label>.start_distance`, `<label>.end_distance` | nonnegative float, mm | 0, 0 | same | Trim the flow-oriented start and end of the selected root | same |
| `<label>.segmentation_filter` | bool or null | null, inherit global true | same | Enable branch-support filtering; label-contained plane centers remain required | `autoflow/core/pipeline.py` |
| `<label>.fov_boundary_filter` | bool or null | null, inherit global true | same | Enable FOV contact warnings for this label | `autoflow/core/pipeline.py` |
| `<label>.fov_boundary_max_fraction` | float [0,1] or null | null, inherit global 0.25 | same | Warning threshold for the outer-ROI perimeter fraction on image-box faces | `autoflow/algorithms/metrics/fov.py` |
| `<label>.smoothing_method` | string or null | null, inherit `radius_adaptive` | label plane rule | Radius-adaptive quadratic fit; savgol and none are explicit alternatives. | `autoflow/plane_rules.py`; `algorithms/path_smoothing.py` |
| `<label>.smoothing_radius_factor` | float or null | null, inherit `2.0` | label plane rule | Half-window in local physical lumen radii. | `autoflow/plane_rules.py`; `algorithms/path_smoothing.py` |
| `<label>.smoothing_max_displacement_ratio` | float or null | null, inherit `0.15` | label plane rule | Maximum point movement / local radius; lumen containment also applies. | `autoflow/plane_rules.py`; `algorithms/path_smoothing.py` |
| `<label>.smoothing_sample_step_mm` | float or null | null, inherit `0.5` | label plane rule | Uniform physical arc-length samples in mm. | `autoflow/plane_rules.py`; `algorithms/path_smoothing.py` |
| `<label>.smoothing_radius_sigma_mm` | float or null | null, inherit `3.0` | label plane rule | Gaussian smoothing scale of the radius along physical arc length, mm. | `autoflow/plane_rules.py`; `algorithms/path_smoothing.py` |
| `<label>.smoothing_backend` | string or null | null, inherit `auto` | label plane rule | Auto selects batched CPU; explicit gpu uses CuPy with equivalent CPU fallback. | `autoflow/plane_rules.py`; `algorithms/path_smoothing.py` |
| `<label>.smoothing_window` | positive int or null | null, inherit global 15 | same | Legacy SG geometry window when smoothing_method=savgol, multiplied by interpolation factor | `autoflow/algorithms/label_planes.py` |
| `<label>.smoothing_polyorder` | nonnegative int or null | null, inherit global 2 | same | Savitzky–Golay order for this label's plane geometry | same |
| `<label>.inter_time` | positive int or null | null, inherit global 10 | same | Path interpolation factor for this label's geometry | same |
| `<label>.when_labels_present` | object with label names, count and placements | optional | Landmark label rule in a plane plan or Python mapping | Replace the base count and placements when every named label occurs in the active segmentation | `autoflow/plane_rules.py`, `autoflow/algorithms/label_planes.py` |
| `<label>.placements[].reference_labels` | list of label names | target-specific reference table | `label_reference_branch` placement | Choose the reference labels for this placement | `autoflow/algorithms/label_branches.py` |
| `<label>.main_path` | legacy enum | absent from landmark plans | explicitly saved old plans only | Discarded for landmark plans; never used as a fallback | `autoflow/plane_rules.py` |

</details>

</details>

## 4　计算、看曲线和显示血流 · Planes & Measurements

点 **Calculate Metrics** 计算切面的基本指标和已勾选的高级指标。选中一个切面，在右侧看净流量曲线，拖动时间轴对照同一期的速度图和 ROI。需要看血流轨迹或估计脉搏波速度时，分别运行 **Generate Streamlines、Pathlines、Set up PWV…**。

[![主动脉 · 选中升主动脉切面，核对测量切片、法向和流量。](handbook-images/aorta-metrics.webp)](handbook-images/aorta-metrics.webp)

*主动脉 · 选中升主动脉切面，核对测量切片、法向和流量。*

<details markdown="1">
<summary>Basic Metrics、曲线与压力差</summary>

[![主动脉 · 基本指标的并行计算设置。](handbook-images/aorta-basic.webp)](handbook-images/aorta-basic.webp)

*主动脉 · 基本指标的并行计算设置。*

[![主动脉 · 选中切面的实测周期曲线。](handbook-images/aorta-curve.webp)](handbook-images/aorta-curve.webp)

*主动脉 · 选中切面的实测周期曲线。*

**Basic Metrics** 计算切面面积、速度、净流量、前向和反向流量及周期汇总。净流量使用沿切面法向的有符号速度；先核对正向、单位和周期是否完整。**Maximum processes** 限制并行进程，小任务可能串行。选中切面后切换曲线或固定汇总项目；插值阶数改变曲线的显示。缺失或过期的值显示为不可用。固定在 Cycle summary 的 Net flow 和 Peak velocity 会从 Plane details 中省略；关闭 Measurements 或取消固定后可在 Plane details 查看。

依次选择两个切面，右键打开 **Calculate Pressure Difference** 子菜单，直接选择压差方法开始计算。结果显示在 Measurements 面板。重建压力场要求两个切面共享压力参考域。压差读数和曲线统一使用 mmHg，Copy summary 同时提供 Pa 和 mmHg。缺相位时显示有效时相数；展开 **Distance details** 查看中心线距离或距离未能计算的原因。

**Local virtual work (experimental)** 从两切面之间连通血管段的 4D Flow 速度估计 `P(A) − P(B)`，计算包含时间加速度、对流和黏性项。它直接输出各心动时相的切面压差，可以在未重建全局压力场时使用。需要原生速度网格上的分割和两端可用的速度采样。不满足这些条件的时相显示为不可用。


**Basic Metrics**

| 界面参数 | 位置 | 含义与用法 | 字段 |
| --- | --- | --- | --- |
| Parallel plane metrics | Plane metrics | 基本切面测量采用自动并行调度，较小工作量可串行完成。 | `use_multithread` |
| Maximum processes | Plane metrics | 自动并行时允许的最大进程数；0 表示按可用逻辑 CPU 数决定。 | `plane_metric_worker_limit` |
| Curve interpolation order | Curves | 曲线绘制用的插值阶数（1–3）；用于显示已测得的采样点。 | `flowrate_spline_order` |
| Show | Pinned metrics | 选择切换曲线时仍固定显示的周期汇总指标。 可选 Net flow (mL/beat)、Signed net flow (mL/beat)、Forward flow (mL/beat)、Reverse flow (mL/beat)、Mean velocity (cm/s)、Peak velocity (cm/s)、Peak flow (mL/s)、Mean area (mm²)、Reflux fraction (%)、Mean WSS (Pa)、Peak WSS (Pa)、Mean TKE (J/m³)、Peak TKE (J/m³)、Mean pressure gradient (kPa/m)、Peak pressure gradient (kPa/m)、Mean relative pressure (Pa)、Peak |relative pressure| (Pa)。 | `pinned_metrics` |

</details>

<details markdown="1">
<summary>Advanced Metrics：按需选择物理量</summary>

[![主动脉 · 勾选要计算的指标系列。](handbook-images/aorta-advanced.webp)](handbook-images/aorta-advanced.webp)

*主动脉 · 勾选要计算的指标系列。*

| 选项 | 何时用、看什么 |
| --- | --- |
| **WSS** | 设定黏度和向内采样距离后核对壁面覆盖。切面某一相没有有效壁面采样时，WSS 曲线在该相断开；查看采样点数及有效时相数。有效的 0 Pa 会保留。 |
| **TKE** | 看湍流动能。需要输入提供 TKE 或可推导它的信号信息。仅有 mag + flow 的病例可继续做其他指标。 |
| **Pressure** | 选择相对压力求解方法，查看压力梯度、相对压力场及有效域内的压降。 |
| **Vortex** | 按需计算涡量幅值、Q 准则或旋涡强度。在体数据图层中检查，注意所选量和单位。 |


**Advanced Metrics**

| 界面参数 | 位置 | 含义与用法 | 字段 |
| --- | --- | --- | --- |
| Calculate | Basic | 勾选本次要计算的高级物理量，TKE 依赖输入能力。 可选 WSS、TKE、Pressure gradient + relative pressure、Vortex。 | `selected_families` |
| Relative pressure method | Basic | 选择从速度场估计相对压力的算法。 可选 PPE、STE 和实验性 WLS。 | `pressure_method` |
| Viscosity (mPa·s) | Advanced::Fluid | 流体动力黏度（mPa·s），用于计算壁面剪切应力等量。 | `viscosity` |
| Density (kg/m³) | Advanced::Fluid | 流体质量密度（kg/m³），用于压力等物理量的换算。 | `rho` |
| Surface smoothing iterations | Advanced::WSS | WSS 计算使用的表面平滑迭代次数。 | `smoothing_iteration` |
| Inward distance (mm or auto) | Advanced::WSS | 从管壁向内采样速度的物理距离（mm），auto 使用算法默认值。 | `inward_distance` |
| Parabolic fitting | Advanced::WSS | 用抛物线形式拟合近壁速度剖面。 | `parabolic_fitting` |
| No-slip condition | Advanced::WSS | 拟合时施加壁面无滑移条件。 | `no_slip_condition` |
| Gaussian σ (vox) | Advanced::Pressure | 压力计算使用的高斯平滑尺度（体素）。 | `pressure_gradient_smoothing_sigma` |
| Support erosion (vox) | Advanced::Pressure | 向内侵蚀压力计算支持域的次数，减少边缘样本。 | `pressure_gradient_support_erosion_iters` |
| Gaussian σ (vox) | Advanced::Vortex | 涡旋指标求导前的高斯平滑尺度（体素）。 | `vortex_smoothing_sigma` |
| Support erosion (vox) | Advanced::Vortex | 向内侵蚀涡旋计算支持域的次数。 | `vortex_support_erosion_iters` |

</details>

<details markdown="1">
<summary>Set up PWV…：沿同一血管测脉搏波速度</summary>

[![主动脉 · 设置 PWV 血管组、路径范围和时延方法。](handbook-images/aorta-pwv.webp)](handbook-images/aorta-pwv.webp)

*主动脉 · 设置 PWV 血管组、路径范围和时延方法。*

用 **Add vessels…** 选择一组血管，双击表格中的 **Vessels** 可以改选，**Remove selected** 删除所选组。**Basic** 设置切面间距与到达时间方法。波形、起止范围、拟合和显示设置在 **Advanced**。


**Set up PWV**

| 界面参数 | 位置 | 含义与用法 | 字段 |
| --- | --- | --- | --- |
| PWV groups | Basic | 选择组成 PWV 分析路径的血管组。 | `groups` |
| Plane interval (mm) | Basic | 沿路径采样 PWV 波形的相邻切面间距（mm）。 | `plane_interval_mm` |
| Start distance (mm) | Basic | 从路径起始端裁去的距离（mm）。 | `start_distance` |
| End distance (mm) | Basic | 从路径末端裁去的距离（mm）。 | `end_distance` |
| Waveform | Basic | 指定用于识别脉搏到达时间的测量波形字段。 | `waveform_key` |
| Method | Basic | 用波脚到达时间差或互相关估计传播时延。 可选 Foot-to-foot、Cross-correlation。 | `transit_time_method` |
| Foot method | Basic | 波脚用上升沿切线或幅度阈值定位。 可选 Tangent、Threshold。 | `foot_method` |
| Path smoothing window | Advanced | 路径 Savitzky–Golay 平滑窗口的采样点数。 | `smoothing_window` |
| Path smoothing order | Advanced | 路径平滑多项式阶数，应小于窗口长度。 | `smoothing_polyorder` |
| Path interpolation factor | Advanced | 几何处理前沿路径插值的倍率。 | `inter_time` |
| Minimum valid planes | Advanced | 得出 PWV 拟合所需的最少有效切面数。 | `minimum_valid_planes` |
| Foot smoothing window | Advanced | 定位波脚前沿时间平滑波形所用的采样窗长。 | `foot_savgol_window` |
| Foot smoothing order | Advanced | 波脚时域平滑的多项式阶数。 | `foot_savgol_polyorder` |
| Foot threshold (%) | Advanced | 使用阈值法时，波形上升至所设幅度百分比的位置定义到达时刻。 | `foot_threshold_percent` |
| Correlation window | Advanced | 在整个周期还是上升段内做波形互相关。 可选 Full cycle、Upstroke。 | `xcorr_window` |
| Correlation interpolation | Advanced | 计算相关时的插值倍率，影响时延搜索步长。 | `xcorr_interp_factor` |
| Allow cycle wrap | Advanced | 估计时间差时允许跨越周期末尾与开头。 | `allow_cycle_wrap` |
| Show PWV planes | Advanced | 在三维视图中显示用于 PWV 的切面。 | `scene_visible` |
| Plane color | Advanced | PWV 切面在三维场景中的颜色。 | `scene_color` |
| Waveform color | Advanced | PWV 图中的波形颜色。 | `plot_color` |
| Fit color | Advanced | 拟合线的颜色。 | `fit_color` |
| Plot DPI | Advanced | PWV 图像导出的每英寸像素数。 | `plot_dpi` |

</details>

<details markdown="1">
<summary>Generate Streamlines 与 Pathlines：播种、积分、播放</summary>

[![主动脉 · 三维瞬时流线的种子区域、播种间距与管径。](handbook-images/aorta-streamlines.webp)](handbook-images/aorta-streamlines.webp)

*主动脉 · 三维瞬时流线的种子区域、播种间距与管径。*

[![主动脉 · 路径线设置窗口。](handbook-images/aorta-pathlines.webp)](handbook-images/aorta-pathlines.webp)

*主动脉 · 路径线设置窗口。*

**Generate Streamlines** 展示每个期相的瞬时速度方向。选择 Full FOV、分割或去噪区域，再选 Uniform grid 或 Random。在 Uniform 下用 **Seed spacing (× voxel)** 调密度，自动值为各轴 3 个体素。**Screen lines** 用屏幕像素设置线宽，**Voxel-scaled tubes** 用最小体素边长的倍数设置管径。预设按“播种间距 × 管径”选择，默认组合为 3× 间距、0.10× 管径；想减轻遮挡时可试 4× 间距、0.2× 管径。

**Pathlines** 在随时间变化的速度场中追踪粒子。默认在切面内按 0.8 mm 间距播种，显示其中 10% 的发射位置。固定色拖尾在粒子经过后 100 ms 淡出。选定切面、路径或全部切面后运行，设置发射期和区域。**Every phase** 在各期释放粒子，**Single batch** 只发射一批。**Short dots / Sparse arrows / Long comets / Dense arrows** 预设改变轨迹外观。**Sample every ½ voxel** 把输出采样步长设为最小体素间距的一半，并允许至少 4096 个采样步。若看不到轨迹，依次检查播种区域、实际种子数、积分终止速度和显示速度下限。


**Generate Streamlines**

| 界面参数 | 位置 | 含义与用法 | 字段 |
| --- | --- | --- | --- |
| Seed region | Basic | 选择允许播种的区域。只会从所选区域内的有效位置开始追踪。 可选 Full FOV、Inside segmented vessels、Noise removed region。 | `seed_region` |
| Seed spacing (× voxel) | Basic | 均匀播种的空间间距。三维流线设置框以体素倍数输入，配置以 mm 保存；0 取各轴 3 倍体素间距。路径线在切面上按 mm 指定。 | `grid_spacing_mm` |
| Seed count | Basic | 固定数量模式下请求的种子数，实际数量由支持域决定。 | `seed_count` |
| Seed ratio | Basic | 随机比例播种时申请的种子占有效体素的比例。 | `seed_ratio` |
| Thickness (px) | Basic | 细线样式的线宽，以屏幕像素计。 | `line_width` |
| Tube diameter (× voxel) | Basic | 管径与最小采集体素边长之比，0.10 表示直径为该边长的 10%。 | `tube_diameter_voxels` |
| Tube diameter (× voxel) | Basic | 配置存储管状轨迹的物理半径（mm）。三维流线界面的 Tube diameter 按体素直径输入。 | `tube_radius` |
| Actual seeds (last run) | Basic | 只读，显示最近一次生成实际使用的种子数量。 | `streamline_seed_info` |
| Seed distribution | Advanced | 均匀网格由间距决定种子密度；随机分布由数量或比例控制。 可选 Random、Uniform grid。 | `seed_distribution` |
| Random seed amount | Advanced | 随机播种时按固定数量或有效体素比例选择起点。 可选 Fixed count、Ratio。 | `seed_mode` |
| Minimum seeds | Advanced | 按比例播种时的最低请求数，受可用区域限制。 | `min_seeds` |
| Random seed | Advanced | 随机采样种子；相同值便于复现相同的起点。 | `rng_seed` |
| Integration step (mm) | Advanced | 沿轨迹积分的物理步长（mm）。较小步长增加计算采样密度。 | `integration_step_mm` |
| Integration device | Advanced | 瞬时三维流线的积分后端。自动优先可用 GPU 并能回退，CPU 使用 VTK。 可选 GPU preferred、CPU (VTK)、GPU (CUDA)。 | `integration_backend` |
| Maximum steps | Advanced | 单条轨迹允许的最大积分步数。 | `max_steps` |
| Integration terminal speed (m/s) | Advanced | 积分停止的速度门限（m/s）。路径线设 0 有利于保留速度变号前后的运动。 | `terminal_speed` |
| Display style | Advanced | 细线按屏幕像素显示；管状轨迹按物理尺寸显示。 可选 Voxel-scaled tubes、Screen lines、Fixed-mm tubes。 | `display_style` |
| Minimum display speed (cm/s) | Advanced | 隐藏速度低于此值的显示片段（cm/s）。只影响绘图。 | `display_min_speed_cm_s` |

**Pathlines**

| 界面参数 | 位置 | 含义与用法 | 字段 |
| --- | --- | --- | --- |
| Seed region | Basic | 选择允许播种的区域。只会从所选区域内的有效位置开始追踪。 可选 Inside segmentation、Inside current contour。 | `pathline_seed_region` |
| Grid spacing (mm) | Basic | 切面上均匀播种网格的物理间距（mm），减小会增加种子密度。 | `pathline_grid_spacing_mm` |
| Seed count / limit | Basic | 按所选路径线采样模式设置种子数或上限。 | `pathline_max_seeds` |
| Seed ratio | Basic | 随机比例播种时申请的种子占有效体素的比例。 | `pathline_seed_ratio` |
| Actual seeds (last run) | Basic | 只读，显示最近一次路径线发射的实际种子数量。 | `pathline_seed_info` |
| Particle release | Advanced::Integration | 选择每期持续释放粒子，或仅在选定期发射一批。 可选 Every phase、Single batch。 | `pathline_release_mode` |
| Seed distribution | Advanced::Integration | 均匀网格由间距决定种子密度；随机分布由数量或比例控制。 可选 Random、Uniform grid。 | `pathline_seed_distribution` |
| Seed mode | Advanced::Integration | 随机播种时按固定数量或有效体素比例选择起点。 可选 Fixed count、Ratio。 | `pathline_seed_mode` |
| Minimum seeds | Advanced::Integration | 按比例播种时的最低请求数，受可用区域限制。 | `pathline_min_seeds` |
| Integration step (mm or auto) | Advanced::Integration | 沿轨迹积分的物理步长（mm）。较小步长增加计算采样密度。 | `pathline_integration_step_mm` |
| Maximum steps | Advanced::Integration | 单条轨迹允许的最大积分步数。 | `pathline_max_steps` |
| Integration terminal speed (m/s) | Advanced::Integration | 积分停止的速度门限（m/s）。路径线设 0 有利于保留速度变号前后的运动。 | `pathline_terminal_speed` |
| Random seed | Advanced::Integration | 随机采样种子；相同值便于复现相同的起点。 | `pathline_rng_seed` |
| Temporal cache (MiB) | Advanced::Integration | 路径线时序速度场准备的缓存预算（MiB）。 | `pathline_temporal_cache_mb` |
| Display style | Advanced::Display | 在已积分轨迹上显示完整轨迹、粒子或短尾迹。 可选 Particles、Particles + short trails、Full history。 | `pathline_display_style` |
| Particle head | Advanced::Display | 使用点或沿局部速度方向的箭头表示粒子头部。 可选 Dot、Arrow。 | `pathline_head_style` |
| Arrow length (mm) | Advanced::Display | 粒子箭头的显示长度（mm）。 | `pathline_arrow_length_mm` |
| Minimum display speed (cm/s) | Advanced::Display | 隐藏速度低于此值的显示片段（cm/s）。只影响绘图。 | `pathline_display_min_speed_cm_s` |
| Trail duration (ms) | Advanced::Display | 各粒子可见尾迹的时间长度（ms）。 | `pathline_trail_duration_ms` |
| Maximum trail length (mm) | Advanced::Display | 可见尾迹的最大弧长（mm），0 取消长度限制。 | `pathline_trail_length_mm` |
| Visible seed fraction | Advanced::Display | 参与显示的已计算播种点比例。减小可减少画面遮挡。 | `pathline_visible_seed_fraction` |
| Tube radius (mm) | Advanced::Display | 路径线的管半径，以 mm 表示。 | `pathline_tube_radius` |
| Color mode | Advanced::Display | 根据切面、血管组、速度、粒子年龄或方向等规则着色。 可选 Random per plane、Per plane、Per group、Fixed color、Velocity magnitude、Particle age、Direction (LR / AP / FH)。 | `pathline_color_mode` |
| Uniform color | Advanced::Display | 固定颜色模式的显示颜色。 | `pathline_color` |

</details>

<details markdown="1">
<summary>Browser、时间轴、2D 和 3D 显示按钮</summary>

[![主动脉 · 选中升主动脉切面，核对测量切片、法向和流量。](handbook-images/aorta-metrics.webp)](handbook-images/aorta-metrics.webp)

*主动脉 · 选中升主动脉切面，核对测量切片、法向和流量。*

| 位置或控件 | 操作和效果 |
| --- | --- |
| **Browser / Appearance** | 用类别图标辨认切面、路径和图层。点击对象查看详情，悬停看完整名称，眼睛图标切换可见性，Ctrl/Shift 多选以调整共有属性。右栏随窗口伸缩，也可拖分隔条调宽；外观与编辑共用同一滚动栏。用 **Choose color…** 选色，**Auto** 恢复自动范围，**Layout…** 调三维色条；改颜色、透明度、色图或 Window/Level 后，在相同相位复核对比度。 |
| **Content / 3D Render** | 选择幅度、PC-MRA、速度分量、速度幅值、解缠差图或已计算物理量。选中切面可看 Through-plane Flow。**3D Render** 将当前量加入三维场景，可选体绘制、MIP 或正交切片。 |
| **Display → Image / Overlays / View / Flow** | 分别管切片插值和窗宽窗位、标签与轮廓、十字线与方位、二维流线及三维轨迹的切片投影。需要原始灰度图时可先关叠加层。**Save defaults** 保存以后沿用的显示偏好，**Restore defaults** 恢复出厂设置。 |
| **Previous / Next、Play / Pause、时间滑块** | 在真实采集期之间切换或播放，同时核对切片、三维图层和曲线游标。用 **Playback → Target playback rate** 设置期望帧率。默认使用 **Plane review**，2D View 固定在 Browser 和 3D 视图之间，选中或编辑切面时保持布局。用 **3D overview / Plane review** 手动调整两块视图的宽度和 2D 切片排布。 |
| **View → Reset Camera / Toggle Axes / White BG / Dark BG** | 找回整体视野、显示坐标轴或切换背景。方向标用于确认观察方向；可在其菜单选择样式或轴向。 |
| **Plane content / Fit lumen / Plane outline** | Default 显示固定外框和平面。其余选项沿用 2D View 中当前可用的指标名和单位。选择指标即显示平滑内轮廓和填色。Show inner contour 可隐藏或恢复叠加，Fit lumen 可让外框包住管腔。播放和切相时按需更新。Colormap 与 2D View 对同一指标的设置同步。 |
| **Settings → Viewer Display Settings… / 3D Background Color…** | 调整切片显示或三维背景。观察同一对象时，先确认改的是二维切片还是三维图层。 |
| **3D Colorbar Layout… / Color limits…** | 前者调色条方向、位置和字号；右击连续色条用后者改上下限，**Reset to automatic** 恢复自动范围。**Apply** 保留布局，**Cancel** 撤回预览。 |

| Marker control | Type | Default | Where configured | Effect | Code owner |
| --- | --- | --- | --- | --- | --- |
| Icon | enum / surface mesh | Penguin | Marker right-click > Icon; local Qt `viewer/orientation_marker` | Replace the 3D marker; imported copy retained locally | `ui/orientation_marker.py` |
| Size | int percent, 50-200 | 100 | Marker right-click > Size; local Qt `viewer/orientation_marker_size` | Scale marker viewport; preserve scene camera | same |
| Left / right, Front / back, Feet / head | direction enums | LR, AP, FH | Marker right-click | Mirror actual 3D display and marker; preserve numerical data | `ui/viewer.py` |

| Parameter / controls | Type | Default | Where configured | Effect | Code owner |
| --- | --- | --- | --- | --- | --- |
| 3D object `clim` | pair of finite floats or None | automatic | Colorbar right-click; selected Browser object; workspace `SceneObject.clim` | Set the named layer's limits; minimum must be smaller than maximum; reset restores automatic range | `ui/scalar_bar_controls.py`, `ui/viewer.py` |
| Image `cmap`, `interpolation` | enums | content default, nearest | Image tab, by Content | scalar palette and display interpolation | `ui/viewer_display.py`, `ui/slice_view.py` |
| Image `range_mode`, `low`, `high` | enum, floats | auto per slice, 0, 100 | Image tab, by Content | per-slice/current-frame/across-phase/manual limits; manual high must exceed low | `ui/viewer_display.py` |
| Segmentation `visible`, `opacity` | bool, float 0–1 | true, current workspace segmentation opacity | Overlays tab | label fill/boundary visibility and opacity | `ui/ortho_viewer.py` |
| Segmentation `mode`, `labels`, `colors`, `line_width` | enum, comma-separated IDs, mapping, float px | fill, all labels, workspace palette, 1.5 px | Overlays tab | fill/outline/both, displayed IDs, per-label colors and boundary width | `ui/ortho_viewer.py`, `ui/slice_view.py` |
| Contours `visible`, `roi_color`, `manual_color`, `line_width`, `opacity`, `dashed` | bool, colors, float px, float 0–1, bool | true, cyan, yellow, 1.8 px, 1, false | Overlays tab | metric/manual ROI styling | `ui/viewer_display.py` |
| Contours `smoothing`, `minimum_points`, `snap_distance` | float px, int, float mm | existing display preferences, normally 0.8, 8, 0 (auto) | Overlays tab | contour display smoothing/filter; endpoint snap remains an ROI editing control | `ui/ortho_viewer.py` |
| Noise `visible`, `opacity`, `color` | bool, float 0–1, color | off, 0.35, red | Overlays tab; quick mask toggle | rejected-region display; the mask must exist | `ui/ortho_viewer.py` |
| Flow appearance / integration | grouped controls | speed colors, jet, 85% opacity | Flow tab | independent planar/projected styles and arrows; see full flow table | `ui/slice_view.py`, `algorithms/slice_streamlines.py` |
| Guides `crosshairs`, `orientation`, `values`, `plane_intersection` | bool | true | View tab | guide and text visibility | `ui/viewer_display.py` |
| Guides `crosshair_color`, `plane_color`, `line_width` | colors, float px | red, yellow, 1 px | View tab | cursor/intersection appearance | `ui/viewer_display.py` |
| View `background`, `zoom`, `linked_zoom`, `order` | color, float 0.1–1, bool, enum | dark, 0.5, false, axial/coronal/sagittal | View tab | background, initial FOV, linked zoom/pan and stack order; title dragging also reorders views | `ui/viewer_display.py`, `ui/ortho_viewer.py` |
| Colorbars `background`, `velocity`, `width`, `font_size` | bool, bool, int px, int pt | true, true, 18, 10 | View tab | image/flow legend visibility and geometry | `ui/viewer_display.py` |

| Parameter / control | Type | Default | Where configured | Effect | Code owner |
| --- | --- | --- | --- | --- | --- |
| `integration_backend` | enum | `"auto"` | `configs/streamlines.json`; Advanced, Integration device | `auto`: CUDA preferred with VTK fallback; `vtk`: force CPU; `cuda`: require CUDA. Changes integration and invalidates phase caches. | `autoflow/algorithms/streamlines.py`, `autoflow/algorithms/streamlines_cuda.py` |
| `2D streamlines`, `3D projection` | bool | off | 2D viewer quick toggles or Flow tab | Independent overlays, including simultaneous use | `autoflow/ui/ortho_viewer.py` |
| `color_mode`, `color` | enum, color | speed; fixed cyan for planar, orange for projection | Flow tab, per mode/view | speed colors or a user-chosen uniform color | `autoflow/ui/slice_view.py` |
| `quantity`, `cmap` | enums | total speed, jet | Flow tab, per mode/view | total or in-plane speed; planar integration still discards the normal component | `autoflow/ui/viewer_display.py`, `autoflow/ui/slice_view.py` |
| `range_mode`, `low`, `high` | enum, floats cm/s | across-phase P99, 0, 100 | Flow tab, per mode/view | fixed across-phase automatic limits or manual limits; legends identify quantity and units | `autoflow/ui/viewer_display.py` |
| `density` | float, 0.25–3 | 1 | Flow tab, planar | seed spacing `4 × min(pixel spacing) / density`; capped at 512 seeds/view | `autoflow/algorithms/slice_streamlines.py` |
| `fraction` | float, 0.01–1 | 1 | Flow tab, projection | display only a fraction of retained 3D pieces; does not generate more trajectories | `autoflow/ui/ortho_viewer.py` |
| `slab` | float, 0.1–100 mm | 3 mm | Flow tab, projection | full thickness centered on each slice; clips segment crossings at both boundaries | `autoflow/algorithms/slice_streamlines.py` |
| `opacity`, `line_width` | float 0–1, float 0.25–8 px | 0.85, 1.5 px | Flow tab, per mode/view | independent overlay opacity and cosmetic line width | `autoflow/ui/slice_view.py` |
| `arrows`, `arrow_size`, `arrow_spacing` | bool, floats mm | true, 1 mm, 8 mm | Flow tab, per mode/view | direction glyph visibility, size and arc-length spacing | `autoflow/ui/slice_view.py` |
| `terminal_speed` | float, cm/s | 1 | Flow tab, planar | minimum tangential speed for 2D integration; main 3D tracer retains its existing m/s parameter | `autoflow/algorithms/slice_streamlines.py` |
| `max_steps`, `max_length` | int 1–800, float mm | 200, 0 (step-limited) | Flow tab, planar | steps per direction and optional displayed arc-length cap | `autoflow/algorithms/slice_streamlines.py`, `autoflow/ui/ortho_viewer.py` |
| `min_length` | float mm | 0 | Flow tab, per mode/view | hide short visible pieces | `autoflow/ui/slice_view.py` |

</details>

<details markdown="1">
<summary>配置文件中的参数与默认值</summary>

<details markdown="1">
<summary>批处理与基本测量 · batch.json</summary>

配置位置：`configs/batch.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `output_dir` | string | `"./results"` | 每个病例结果目录的上级路径，CLI 相对路径从运行命令的目录解析。 | `autoflow/processing.py` |
| `skip_derived` | bool | `false` | 跳过可选的衍生指标及其导出。 | `autoflow/processing.py` |
| `skip_wss` | bool | `false` | 跳过壁面剪切应力计算。 | `autoflow/processing.py` |
| `skip_tke` | bool | `false` | 跳过湍流动能计算。 | `autoflow/processing.py` |
| `skip_pressure_gradient` | bool | `false` | 跳过压力梯度、相对压力与相应压降输出。 | `autoflow/processing.py` |
| `skip_plane_metrics` | bool | `false` | 跳过基本切面定量及相应导出，依赖它们的分析也受影响。 | `autoflow/processing.py` |
| `use_multithread` | bool | `true` | 基本切面测量采用自动并行调度，较小工作量可串行完成。 | `autoflow/algorithms/metrics/planes.py` |
| `plane_metric_worker_limit` | int | `0` | 自动并行时允许的最大进程数；0 表示按可用逻辑 CPU 数决定。 | `autoflow/algorithms/metrics/planes.py` |
| `reuse_planes` | string | `""` | 指定切面坐标 JSON 或包含病例坐标的目录，由目标病例重新计算测量。 | `autoflow/processing.py` |

</details>

<details markdown="1">
<summary>流体常数 · fluid.json</summary>

配置位置：`configs/fluid.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `rho` | float | `1060.0` | 流体质量密度（kg/m³），用于压力等物理量的换算。 | `autoflow/algorithms/metrics/wss.py; autoflow/algorithms/metrics/pressure.py; autoflow/algorithms/metrics/tke.py` |
| `viscosity` | float | `4.0` | 流体动力黏度（mPa·s），用于计算壁面剪切应力等量。 | `autoflow/algorithms/metrics/wss.py; autoflow/algorithms/metrics/pressure.py; autoflow/algorithms/metrics/tke.py` |

</details>

<details markdown="1">
<summary>壁面剪切应力 · wss.json</summary>

配置位置：`configs/wss.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `smoothing_iteration` | int | `200` | WSS 计算使用的表面平滑迭代次数。 | `autoflow/algorithms/metrics/wss.py` |
| `inward_distance` | string | `"auto"` | 从管壁向内采样速度的物理距离（mm），auto 使用算法默认值。 | `autoflow/algorithms/metrics/wss.py` |
| `parabolic_fitting` | bool | `true` | 用抛物线形式拟合近壁速度剖面。 | `autoflow/algorithms/metrics/wss.py` |
| `no_slip_condition` | bool | `true` | 拟合时施加壁面无滑移条件。 | `autoflow/algorithms/metrics/wss.py` |
| `render.cmap` | string | `"turbo"` | 将物理数值映射到颜色的色图。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.opacity` | float | `1.0` | 显示不透明度，0 透明，1 完全不透明。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.color_gamma` | positive float | `0.8` | 调整色图非线性映射的指数，改变低值与高值的视觉对比。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/rendering/datasets.py` |
| `render.clim` | list | `[0.0,5.0]` | 颜色映射的下限与上限，null 使用自动范围。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.show_scalar_bar` | bool | `true` | 是否在该物理量的图层旁显示色条。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |

</details>

<details markdown="1">
<summary>湍流动能 · tke.json</summary>

配置位置：`configs/tke.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `render.cmap` | string | `"plasma"` | 将物理数值映射到颜色的色图。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.opacity` | float | `1.0` | 显示不透明度，0 透明，1 完全不透明。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.color_gamma` | positive float | `0.55` | 调整色图非线性映射的指数，改变低值与高值的视觉对比。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/rendering/datasets.py` |
| `render.mode` | enum | `"surface"` | Surface: opaque valid energy, transparent NaNs. Volume: optional composite volume transfer. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/rendering/datasets.py` |
| `render.volume.opacity_points` | list | `[[0.0,0.0],[0.05,0.0],[0.2,0.015],[0.45,0.08],[0.7,0.25],[1.0,0.65]]` | Piecewise-linear [range fraction, opacity] pairs; first [0,0], last fraction 1, strictly increasing fractions. Zero energy stays transparent. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.volume.shade` | bool | `false` | Enable volume lighting; false preserves quantitative colours. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.volume.blending` | string | `"composite"` | Volume blending: composite, maximum, minimum, average or additive. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.volume.interpolation` | string | `"linear"` | Volume sampling interpolation: linear or nearest. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.volume.opacity_unit_distance_scale` | float | `1.0` | Positive multiplier for max(mean voxel spacing, 0.1 mm) in the volume opacity transfer function. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.clim` | list | `[0.0,100.0]` | 颜色映射的下限与上限，null 使用自动范围。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.show_scalar_bar` | bool | `true` | 是否在该物理量的图层旁显示色条。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |

</details>

<details markdown="1">
<summary>压力与压力梯度 · pressure_gradient.json</summary>

配置位置：`configs/pressure_gradient.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `method` | string | `"ppe"` | 选择相对压力场求解方法。 | `autoflow/algorithms/metrics/pressure.py` |
| `smoothing_sigma` | float | `0.0` | 高斯平滑标准差，具体作用域由当前模块决定。 | `autoflow/algorithms/metrics/pressure.py` |
| `support_erosion_iters` | int | `0` | 在计算前将有效支持域向内腐蚀的体素层数。 | `autoflow/algorithms/metrics/pressure.py` |
| `use_convective_acceleration` | bool | `true` | 压力估计计入对流加速度项。 | `autoflow/algorithms/metrics/pressure.py` |
| `render.cmap` | string | `"viridis"` | 将物理数值映射到颜色的色图。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.opacity` | float | `1.0` | 显示不透明度，0 透明，1 完全不透明。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.color_gamma` | positive float | `0.55` | 调整色图非线性映射的指数，改变低值与高值的视觉对比。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/rendering/datasets.py` |
| `render.relative_pressure.cmap` | string | `"RdBu_r"` | 将物理数值映射到颜色的色图。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.relative_pressure.opacity` | float | `1.0` | 显示不透明度，0 透明，1 完全不透明。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.relative_pressure.color_gamma` | positive float | `0.65` | 调整色图非线性映射的指数，改变低值与高值的视觉对比。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/rendering/datasets.py` |
| `render.relative_pressure.clim` | optional / null | `null` | 颜色映射的下限与上限，null 使用自动范围。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.relative_pressure.show_scalar_bar` | bool | `true` | 是否在该物理量的图层旁显示色条。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.clim` | optional / null | `null` | 颜色映射的下限与上限，null 使用自动范围。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.show_scalar_bar` | bool | `true` | 是否在该物理量的图层旁显示色条。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |

</details>

<details markdown="1">
<summary>涡旋 · vortex.json</summary>

配置位置：`configs/vortex.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `smoothing_sigma` | float | `0.0` | 高斯平滑标准差，具体作用域由当前模块决定。 | `autoflow/algorithms/metrics/vortex.py` |
| `support_erosion_iters` | int | `1` | 在计算前将有效支持域向内腐蚀的体素层数。 | `autoflow/algorithms/metrics/vortex.py` |
| `render.vorticity_magnitude.cmap` | string | `"turbo"` | 将物理数值映射到颜色的色图。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.vorticity_magnitude.opacity` | float | `1.0` | 显示不透明度，0 透明，1 完全不透明。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.vorticity_magnitude.color_gamma` | positive float | `0.8` | 调整色图非线性映射的指数，改变低值与高值的视觉对比。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/rendering/datasets.py` |
| `render.vorticity_magnitude.clim` | optional / null | `null` | 颜色映射的下限与上限，null 使用自动范围。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.vorticity_magnitude.show_scalar_bar` | bool | `true` | 是否在该物理量的图层旁显示色条。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.q_criterion.cmap` | string | `"RdBu_r"` | 将物理数值映射到颜色的色图。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.q_criterion.opacity` | float | `1.0` | 显示不透明度，0 透明，1 完全不透明。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.q_criterion.color_gamma` | positive float | `0.65` | 调整色图非线性映射的指数，改变低值与高值的视觉对比。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/rendering/datasets.py` |
| `render.q_criterion.clim` | optional / null | `null` | 颜色映射的下限与上限，null 使用自动范围。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.q_criterion.show_scalar_bar` | bool | `true` | 是否在该物理量的图层旁显示色条。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.swirling_strength.cmap` | string | `"turbo"` | 将物理数值映射到颜色的色图。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.swirling_strength.opacity` | float | `1.0` | 显示不透明度，0 透明，1 完全不透明。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.swirling_strength.color_gamma` | positive float | `0.8` | 调整色图非线性映射的指数，改变低值与高值的视觉对比。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/rendering/datasets.py` |
| `render.swirling_strength.clim` | optional / null | `null` | 颜色映射的下限与上限，null 使用自动范围。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.swirling_strength.show_scalar_bar` | bool | `true` | 是否在该物理量的图层旁显示色条。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |

</details>

<details markdown="1">
<summary>脉搏波速度 · pwv.json</summary>

配置位置：`configs/pwv.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `enabled` | bool | `true` | 启用 PWV 分析，需有可用的测量组、波形与时序标定。 | `autoflow/algorithms/pwv.py` |
| `groups` | list | `[{"name":"Portal Vein","labels":["PV"]}]` | 选择组成 PWV 分析路径的血管组。 | `autoflow/algorithms/pwv.py` |
| `plane_interval_mm` | float | `5.0` | 沿路径采样 PWV 波形的相邻切面间距（mm）。 | `autoflow/algorithms/pwv.py` |
| `start_distance` | float | `0.0` | 从路径起始端裁去的距离（mm）。 | `autoflow/algorithms/pwv.py` |
| `end_distance` | float | `0.0` | 从路径末端裁去的距离（mm）。 | `autoflow/algorithms/pwv.py` |
| `smoothing_window` | int | `15` | 路径 Savitzky–Golay 平滑窗口的采样点数。 | `autoflow/algorithms/pwv.py` |
| `smoothing_polyorder` | int | `2` | 路径平滑多项式阶数，应小于窗口长度。 | `autoflow/algorithms/pwv.py` |
| `inter_time` | int | `10` | 几何处理前沿路径插值的倍率。 | `autoflow/algorithms/pwv.py` |
| `waveform_key` | string | `"flowrate_mL_s"` | 指定用于识别脉搏到达时间的测量波形字段。 | `autoflow/algorithms/pwv.py` |
| `transit_time_method` | string | `"foot_to_foot"` | 用波脚到达时间差或互相关估计传播时延。 | `autoflow/algorithms/pwv.py` |
| `foot_method` | string | `"tangent"` | 波脚用上升沿切线或幅度阈值定位。 | `autoflow/algorithms/pwv.py` |
| `foot_savgol_window` | int | `5` | 定位波脚前沿时间平滑波形所用的采样窗长。 | `autoflow/algorithms/pwv.py` |
| `foot_savgol_polyorder` | int | `2` | 波脚时域平滑的多项式阶数。 | `autoflow/algorithms/pwv.py` |
| `foot_threshold_percent` | float | `10.0` | 使用阈值法时，波形上升至所设幅度百分比的位置定义到达时刻。 | `autoflow/algorithms/pwv.py` |
| `xcorr_window` | string | `"full"` | 在整个周期还是上升段内做波形互相关。 | `autoflow/algorithms/pwv.py` |
| `xcorr_interp_factor` | int | `10` | 计算相关时的插值倍率，影响时延搜索步长。 | `autoflow/algorithms/pwv.py` |
| `allow_cycle_wrap` | bool | `true` | 估计时间差时允许跨越周期末尾与开头。 | `autoflow/algorithms/pwv.py` |
| `minimum_valid_planes` | int | `2` | 得出 PWV 拟合所需的最少有效切面数。 | `autoflow/algorithms/pwv.py` |
| `scene_visible` | bool | `true` | 在三维视图中显示用于 PWV 的切面。 | `autoflow/algorithms/pwv.py` |
| `scene_color` | string | `"#ffd43b"` | PWV 切面在三维场景中的颜色。 | `autoflow/algorithms/pwv.py` |
| `plot_color` | string | `"#2b8a3e"` | PWV 图中的波形颜色。 | `autoflow/algorithms/pwv.py` |
| `fit_color` | string | `"#f08c00"` | 拟合线的颜色。 | `autoflow/algorithms/pwv.py` |
| `plot_dpi` | int | `160` | PWV 图像导出的每英寸像素数。 | `autoflow/algorithms/pwv.py` |

</details>

<details markdown="1">
<summary>瞬时流线 · streamlines.json</summary>

配置位置：`configs/streamlines.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `integration_backend` | enum | `"auto"` | 瞬时三维流线的积分后端。自动优先可用 GPU 并能回退，CPU 使用 VTK。 | `autoflow/algorithms/streamlines.py`; `autoflow/algorithms/streamlines_cuda.py` |
| `seed_ratio` | float | `0.1` | 随机比例播种时申请的种子占有效体素的比例。 | `autoflow/algorithms/streamlines.py` |
| `max_steps` | int | `200` | 单条轨迹允许的最大积分步数。 | `autoflow/algorithms/streamlines.py` |
| `min_seeds` | int | `50` | 按比例播种时的最低请求数，受可用区域限制。 | `autoflow/algorithms/streamlines.py` |
| `terminal_speed` | float | `0.01` | 积分停止的速度门限（m/s）。路径线设 0 有利于保留速度变号前后的运动。 | `autoflow/algorithms/streamlines.py` |
| `rng_seed` | int | `0` | 随机采样种子；相同值便于复现相同的起点。 | `autoflow/algorithms/streamlines.py` |
| `tube_radius` | float | `0.05` | 配置存储管状轨迹的物理半径（mm）。三维流线界面的 Tube diameter 按体素直径输入。 | `autoflow/ui/viewer.py`; `autoflow/rendering/videos.py` |
| `seed_region` | enum | `"segmentation"` | 选择允许播种的区域。只会从所选区域内的有效位置开始追踪。 | `autoflow/algorithms/flow_seeding.py` |
| `seed_distribution` | enum | `"uniform"` | 均匀网格由间距决定种子密度；随机分布由数量或比例控制。 | `autoflow/algorithms/flow_seeding.py` |
| `seed_mode` | string | `"ratio"` | 随机播种时按固定数量或有效体素比例选择起点。 | `autoflow/algorithms/streamlines.py` |
| `seed_count` | int | `1000` | 固定数量模式下请求的种子数，实际数量由支持域决定。 | `autoflow/algorithms/streamlines.py` |
| `grid_spacing_mm` | nonnegative float mm | `0.0` | 均匀播种的空间间距。三维流线设置框以体素倍数输入，配置以 mm 保存；0 取各轴 3 倍体素间距。路径线在切面上按 mm 指定。 | `autoflow/algorithms/flow_seeding.py` |
| `integration_step_mm` | positive float or null | `null` | 沿轨迹积分的物理步长（mm）。较小步长增加计算采样密度。 | `autoflow/algorithms/streamlines.py` |
| `display_style` | enum | `"voxel_tubes"` | 选择细线或管状流线；路径线可选择整条历史轨迹、粒子或短尾迹。 | `autoflow/ui/viewer.py`; `autoflow/rendering/videos.py` |
| `tube_diameter_voxels` | float | `0.10` | 管径与最小采集体素边长之比，0.10 表示直径为该边长的 10%。 | `autoflow/algorithms/streamlines.py` |
| `display_min_speed_cm_s` | nonnegative float cm/s | `0.0` | 隐藏速度低于此值的显示片段（cm/s）。只影响绘图。 | `autoflow/algorithms/flow_display.py` |
| `render.cmap` | string | `"jet"` | 将物理数值映射到颜色的色图。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.opacity` | float | `1.0` | 显示不透明度，0 透明，1 完全不透明。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.line_width` | float | `1.0` | 细线样式的线宽，以屏幕像素计。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.color_gamma` | positive float | `1.0` | 调整色图非线性映射的指数，改变低值与高值的视觉对比。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/rendering/datasets.py` |
| `render.clim` | optional / null | `null` | 颜色映射的下限与上限，null 使用自动范围。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `render.show_scalar_bar` | bool | `true` | 是否在该物理量的图层旁显示色条。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |

</details>

<details markdown="1">
<summary>粒子路径线 · pathlines.json</summary>

配置位置：`configs/pathlines.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `seed_ratio` | float | `0.2` | 随机比例播种时申请的种子占有效体素的比例。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `max_steps` | int | `200` | 单条轨迹允许的最大积分步数。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `min_seeds` | int | `50` | 按比例播种时的最低请求数，受可用区域限制。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `seed_mode` | string | `"fixed"` | 随机播种时按固定数量或有效体素比例选择起点。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `seed_count` | int | `250` | 固定数量模式下请求的种子数，实际数量由支持域决定。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `terminal_speed` | float | `0.0` | 积分停止的速度门限（m/s）。路径线设 0 有利于保留速度变号前后的运动。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `rng_seed` | int | `0` | 随机采样种子；相同值便于复现相同的起点。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `tube_radius` | float | `0.25` | 路径线管半径（mm）。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `color` | string | `"deepskyblue"` | 固定颜色模式的显示颜色。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `color_mode` | enum | `"uniform"` | 根据切面、血管组、速度、粒子年龄或方向等规则着色。 | `autoflow/algorithms/flow_display.py`; `autoflow/ui/viewer.py` |
| `temporal_cache_mb` | float | `512.0` | 路径线时序速度场准备的缓存预算（MiB）。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `seed_region` | enum | `"segmentation"` | 选择允许播种的区域。只会从所选区域内的有效位置开始追踪。 | `autoflow/algorithms/flow_seeding.py`; `autoflow/ui/app.py` |
| `seed_distribution` | enum | `"uniform"` | 均匀网格由间距决定种子密度；随机分布由数量或比例控制。 | `autoflow/algorithms/flow_seeding.py` |
| `grid_spacing_mm` | positive float mm | `0.8` | 切面上均匀播种的网格间距（mm）。 | `autoflow/algorithms/flow_seeding.py` |
| `integration_step_mm` | positive float or null | `null` | 沿轨迹积分的物理步长（mm）。较小步长增加计算采样密度。 | `autoflow/algorithms/streamlines.py` |
| `display_style` | enum | `"trails"` | 选择细线或管状流线；路径线可选择整条历史轨迹、粒子或短尾迹。 | `autoflow/algorithms/flow_display.py` |
| `display_min_speed_cm_s` | nonnegative float cm/s | `0.0` | 隐藏速度低于此值的显示片段（cm/s）。只影响绘图。 | `autoflow/algorithms/flow_display.py` |
| `trail_duration_ms` | positive float ms | `100.0` | 各粒子可见尾迹的时间长度（ms）。 | `autoflow/algorithms/flow_display.py` |
| `release_mode` | enum | `"continuous"` | 选择每期持续释放粒子，或仅在选定期发射一批。 | `autoflow/algorithms/streamlines.py`; `autoflow/ui/app.py` |
| `trail_length_mm` | nonnegative float mm | `0.0` | 可见尾迹的最大弧长（mm），0 取消长度限制。 | `autoflow/algorithms/flow_display.py` |
| `visible_seed_fraction` | float, 0–1 | `0.10` | 参与显示的已计算播种点比例。减小可减少画面遮挡。 | `autoflow/algorithms/flow_display.py` |
| `head_style` | enum | `"dot"` | 使用点或沿局部速度方向的箭头表示粒子头部。 | `autoflow/algorithms/flow_display.py` |
| `arrow_length_mm` | positive float mm | `3.0` | 粒子箭头的显示长度（mm）。 | `autoflow/algorithms/flow_display.py` |

</details>

<details markdown="1">
<summary>窗口外观 · ui.json</summary>

配置位置：`configs/ui.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `theme` | enum | `"dark"` | 窗口和图表配色，可用深色或浅色。 | `autoflow/ui/theme.py; autoflow/ui/app.py; autoflow/ui/analysis_plotting.py` |
| `background_color` | string | `"#1d2025"` | 三维视图与视频的背景色，可用颜色名或十六进制 RGB。 | `autoflow/config.py; autoflow/ui/app.py; autoflow/rendering/videos.py` |

</details>

<details markdown="1">
<summary>渲染样式 · render_style.json</summary>

配置位置：`configs/render_style.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `anti_aliasing` | string | `"auto"` | 渲染边缘的抗锯齿方式。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `metric_surface.smoothing_sigma` | nonnegative float | `0.7` | 高斯平滑标准差，具体作用域由当前模块决定。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/rendering/datasets.py` |
| `metric_surface.surface_smoothing_iterations` | nonnegative int | `60` | Smoothing iterations on the cleaned display lumen surface. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/rendering/datasets.py` |
| `metric_surface.surface_taubin_iterations` | nonnegative int | `80` | Taubin smoothing passes after initial surface smoothing, pass band 0.08; display geometry only. | `autoflow/rendering/datasets.py` |
| `metric_surface.max_projection_distance_voxels` | nonnegative float | `2.5` | Maximum same-label distance to a valid source in native voxel units; farther display points are NaN. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/rendering/datasets.py` |
| `metric_surface.scalar_smoothing_iterations` | nonnegative int | `5` | Local validity-weighted interpolation passes; unavailable points stay unavailable. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/rendering/datasets.py` |
| `context.color` | string | `"#8eb6c7"` | 固定颜色模式的显示颜色。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `context.opacity` | float | `0.27` | 显示不透明度，0 透明，1 完全不透明。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `text.dark` | string | `"#17212b"` | Text and colourbar-label colour on a light background. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `text.light` | string | `"#edf2f7"` | Text and colourbar-label colour on a dark background. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `surfaces.anatomical.smooth_shading` | bool | `true` | Interpolate anatomical surface normals for a smooth appearance. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `surfaces.anatomical.lighting` | bool | `true` | Enable VTK surface lighting; quantitative meshes default to false to preserve mapped colours. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `surfaces.anatomical.ambient` | float | `0.3` | Ambient lighting coefficient between zero and one. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `surfaces.anatomical.diffuse` | float | `0.7` | Diffuse lighting coefficient between zero and one. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `surfaces.anatomical.specular` | float | `0.045` | Specular lighting coefficient between zero and one. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `surfaces.anatomical.specular_power` | float | `25.0` | Specular highlight exponent, nonnegative. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `surfaces.quantitative.lighting` | bool | `false` | Enable VTK surface lighting; quantitative meshes default to false to preserve mapped colours. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `surfaces.quantitative.nan_color` | string | `"#8296a8"` | Fallback colour for invalid scalar values; nan_opacity=0 hides them. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `surfaces.quantitative.nan_opacity` | float | `0.0` | Opacity for invalid scalar values, between zero and one; does not replace numerical NaNs. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `surfaces.quantitative.interpolate_before_map` | bool | `true` | Interpolate scalar values before applying the colormap. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |

</details>

<details markdown="1">
<summary>色条 · colorbar.json</summary>

配置位置：`configs/colorbar.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `show` | bool | `true` | Master colourbar visibility switch for GUI and offline movies. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `bar_cfg.position_x` | float | `0.47` | 色条起点的水平位置，占视口宽度的比例。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `bar_cfg.position_y` | float | `0.045` | 色条起点的垂直位置，占视口高度的比例。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `bar_cfg.height` | float | `0.12` | 色条在视口内的归一化高度。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `bar_cfg.width` | float | `0.48` | 色条在视口内的归一化宽度。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `bar_cfg.title_font_size` | int | `14` | 色条标题字号。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `bar_cfg.label_font_size` | int | `12` | 色条刻度字号。 | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `bar_cfg.vertical` | bool | `false` | Use a vertical colourbar. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `bar_cfg.n_labels` | int | `2` | Number of scalar tick labels. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `bar_cfg.fmt` | string | `"%.0f"` | Printf format for tick values. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `bar_cfg.font_family` | string | `"arial"` | VTK family (arial, courier, times). Arial uses an installed UI sans-serif when available; explicit courier and times are retained. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `bar_cfg.bold` | bool | `false` | Use bold label and title text. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `bar_cfg.italic` | bool | `false` | Use italic label and title text. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `bar_cfg.shadow` | bool | `false` | Draw text shadows. | `autoflow/config.py; autoflow/rendering/style.py; autoflow/ui/viewer.py; autoflow/rendering/videos.py` |

</details>

</details>
<details markdown="1">
<summary>结构化参数与取值</summary>

<details markdown="1">
<summary>PWV 组对象</summary>

| Parameter | Type | Default | Where configured | Effect | Code owner |
| --- | --- | --- | --- | --- | --- |
| `name` | string | Portal Vein in shipped group | pwv.groups[] | Result/scene/plot group identifier | `autoflow/algorithms/pwv.py` |
| `labels` | list[string/int] | [PV] in shipped group | same | Vessel classes participating in the PWV path | same |

</details>

</details>

## 5　复核并导出 · Review & Export

打开 **Review & Export**，也可以用 Browser 的 **… → Review & Export** 直达。点 **View QC Report**。黄色标记报告区，蓝色标记切面导出，青绿色标记视频。在 **Overview** 找到需要复核的问题，在 **Processing** 查触发问题的步骤，再到 **3D Review** 对照对应血管、切面及曲线。若需修正，回到相应阶段编辑并重算，再导出。用 **Open folder** 检查本病例的结果目录。

[![主动脉 · 在本病例的导出页选择报告、坐标、测量或视频。](handbook-images/aorta-export.webp)](handbook-images/aorta-export.webp)

*主动脉 · 在本病例的导出页选择报告、坐标、测量或视频。*

<details markdown="1">
<summary>质控标记、批量复核和报告</summary>

[![主动脉 · 该病例实际生成的 QC 报告。](handbook-images/aorta-qc-report.webp)](handbook-images/aorta-qc-report.webp)

*主动脉 · 该病例实际生成的 QC 报告。*

[![主动脉 · 程序内的 QC 标记和复核面板。](handbook-images/aorta-qc-marks.webp)](handbook-images/aorta-qc-marks.webp)

*主动脉 · 程序内的 QC 标记和复核面板。*

| 控件 | 怎么用 |
| --- | --- |
| **阶段问题提示** | 点击当前操作阶段显示的问题，查看证据和空间位置。选定当前问题后用 **Mark selected issue reviewed** 记录已查看。 |
| **Refresh QC / Generate full segmentation QC** | 前者刷新当前质控，后者按需生成逐标签、逐期的详细证据。Warning 表示需复核，Error 可沿 Processing 回查失败步骤。 |
| **批量 HTML 报告** | 用浏览器打开已有批量报告；筛选病例后可用 **Pass / 1** 通过并前进，**Not passed / 2** 保留当前病例以便写备注。浏览器保留该批次的人工判断。用 **Planes changed** 找出需再看的病例。要合并已审报告可用 **Select visible / Clear / Merge selected** 选择、清空或合并所选病例。 |
| **QC Results (JSON)… / Analysis Report (HTML)…** | 前者保存 `quality_report.json`；后者选择目标和报告内容，生成 `analysis_report.html`。需要某切面的截图时先选中该面。分享含视频的报告时保留配套媒体及相对目录。 |
| **File → Save Workspace / Save Workspace As…** | 首次保存选择 `.aflow` 文件，之后 Ctrl+S 更新该文件。用 **Open Workspace…** 恢复病例、分割、切面和已保存的测量。 |
| **File → Save Segmentation As…** | 将当前标签另存为 H5、NIfTI、NPY 或 NPZ。 |
| **Default folder… / Open folder** | 修改默认结果根目录或打开当前病例结果目录。 |

</details>

<details markdown="1">
<summary>选择导出内容：数值、坐标、QC 视频或当前视图</summary>

[![主动脉 · 导出旋转三维视图的帧率、旋转轴及分辨率。](handbook-images/aorta-video.webp)](handbook-images/aorta-video.webp)

*主动脉 · 导出旋转三维视图的帧率、旋转轴及分辨率。*

| 按钮 | 怎么用、会得到什么 |
| --- | --- |
| **Plane Measurements (JSON)…** | 导出切面测量。确认测量已更新后，选保存位置写出当前有效测量的 `plane_metrics.json`。 |
| **Plane Coordinates (JSON)…** | 导出可复用的位置与法向。选中了几个切面就导出这些，未选中时导出全部。跨病例复用时在目标病例重新确定轮廓和数值。 |
| **QC Videos (MP4)…** | 为已计算且当前可用的图层生成质控视频并关联报告。某个高级指标没有视频时，先确认是否计算过该指标。 |
| **Metric Videos (MP4)…** | 选择切面、WSS、TKE、压力梯度或流线等视频系列，核对已生成的数据、画幅和 FPS。 |
| **Current 3D View (MP4)…** | 按当前可见图层、相机、颜色和范围录制。选 FPS、分辨率及 **Cardiac cycles**，从当前期相开始。 |
| **Rotating 3D View (MP4)…** | 设 **Rotation axis**（屏幕或患者轴）、**Direction**、**Angle**、**Rotation speed**。例如 360°、30°/s 旋转一圈约需 12 秒，Duration 显示实际编码帧数与时长。**Hide lower-left orientation marker** 控制导出视频中的方向标。 |

</details>

<details markdown="1">
<summary>配置文件中的参数与默认值</summary>

<details markdown="1">
<summary>视频 · video_exporting.json</summary>

配置位置：`configs/video_exporting.json`。

| 字段 | 类型 | 默认值 | 含义与单位 | 实现位置 |
| --- | --- | --- | --- | --- |
| `fps` | int | `12` | 导出视频每秒编码的帧数。 | `autoflow/rendering/videos.py` |
| `plane_rotation_frames` | int | `180` | 切面旋转视频使用的帧数。 | `autoflow/rendering/videos.py` |
| `make_plane_video` | bool | `false` | 输出测量切面视频。 | `autoflow/rendering/videos.py` |
| `make_wss_video` | bool | `false` | 输出可用的壁面剪切应力视频。 | `autoflow/rendering/videos.py` |
| `make_pressure_gradient_video` | bool | `false` | 输出可用的压力梯度视频。 | `autoflow/rendering/videos.py` |
| `make_streamlines_video` | bool | `false` | 输出瞬时流线视频。 | `autoflow/rendering/videos.py` |
| `make_tke_video` | bool | `false` | 输出输入支持的湍流动能视频。 | `autoflow/rendering/videos.py` |
| `camera_view` | string | `"right"` | 设定视频起始观察方向。 | `autoflow/rendering/videos.py` |
| `camera_distance_scale` | float | `1.5` | 缩放相机距场景的距离，影响构图。 | `autoflow/rendering/videos.py` |
| `rotate_dynamic_video` | bool | `true` | 导出动态视频时绕场景旋转相机。 | `autoflow/rendering/videos.py` |
| `dynamic_rotation_frames` | int | `180` | 动态视频旋转一圈使用的帧数。 | `autoflow/rendering/videos.py` |
| `dynamic_rotation_elevation_deg` | float | `10.0` | 动态旋转时的相机仰角（度）。 | `autoflow/rendering/videos.py` |
| `dynamic_time_repeat` | int | `3` | 旋转过程中重复心动周期的次数。 | `autoflow/rendering/videos.py` |
| `add_plane_idx` | bool | `true` | 在切面视频标注切面编号。 | `autoflow/rendering/videos.py` |
| `add_path_idx` | bool | `false` | 在切面视频标注对应路径编号。 | `autoflow/rendering/videos.py` |
| `window_size` | list | `[1600,1200]` | 导出视频画面的宽、高（像素）。 | `autoflow/rendering/videos.py` |
| `plane_video.show_skeleton` | bool | `true` | Show the skeleton in plane videos. | `autoflow/rendering/videos.py` |
| `plane_video.skeleton_point_size` | float | `5.0` | Rendered skeleton-point size in pixels. | `autoflow/rendering/videos.py` |
| `plane_video.label.prefix` | string | `""` | Text prepended to each plane-video label. | `autoflow/rendering/videos.py` |
| `plane_video.label.font_size` | int | `20` | Plane-label font size in points. | `autoflow/rendering/videos.py` |
| `plane_video.label.text_color` | string | `"black"` | Plane-label text colour. | `autoflow/rendering/videos.py` |
| `plane_video.label.shape_color` | string | `"yellow"` | Background/outline colour of the plane-label shape. | `autoflow/rendering/videos.py` |
| `plane_video.label.shape_opacity` | float | `0.3` | Opacity of the plane-label shape between zero and one. | `autoflow/rendering/videos.py` |
| `plane_video.default.skeleton_color` | string | `""` | Skeleton-colour override for plane videos; empty uses the group/default scene colour. | `autoflow/rendering/videos.py` |
| `plane_video.default.plane_size` | float or null | `null` | Optional video-specific side length in mm; null follows `planes.render.plane_size_mm`. | `autoflow/rendering/videos.py` |
| `plane_video.default.plane_color` | string | `"yellow"` | 切面标记的颜色。 | `autoflow/rendering/videos.py` |
| `plane_video.default.plane_opacity` | float | `0.75` | 切面显示的不透明度（0–1）。 | `autoflow/rendering/videos.py` |
| `plane_video.groups` | object | `{}` | 选择组成 PWV 分析路径的血管组。 | `autoflow/rendering/videos.py` |

</details>

</details>
<details markdown="1">
<summary>结构化参数与取值</summary>

<details markdown="1">
<summary>按组覆盖视频样式</summary>

| Parameter | Type | Default | Where configured | Effect / units | Code owner |
| --- | --- | --- | --- | --- | --- |
| `skeleton_color` | colour string | empty: resolved group colour | video_exporting.plane_video.groups.<name> | Colour of group skeleton in plane video | `autoflow/rendering/videos.py` |
| `plane_size` | float/null | 10 in shipped plane_video.default | same | Plane marker size in mm; null uses inferred dimensions | same |
| `plane_color` | colour string | yellow | same | Plane marker colour | same |
| `plane_opacity` | float | 0.75 | same | Plane marker opacity, 0–1 | same |

</details>

</details>

<details markdown="1">
<summary>批处理与 Python：同一套步骤的其它入口</summary>

单病例或目录批处理可运行 `autoflow-run case.h5 --output-dir results`。加 `--segmentation-only` 只处理分割，要额外算壁面剪切应力和压力梯度可加 `--with wss,pg`。先核对一个病例的坐标、方向和结果，再把输入换成批量目录。

```python
from autoflow.api import AutoFlowConfig, run_case

config = AutoFlowConfig.from_config_dir()
result = run_case("case.h5", output_dir="results/case", config=config)
```

编排多个病例用 `run_batch(config)`；要在 Python 中持有可逐步处理的工作区可用 `build_workspace(config)`。下面的 CLI 表列出解析器接受的参数，API 表列出直接构造配置对象时的类默认值。模块 JSON 的默认值见每一步的参数表，显式覆盖的值优先。

</details>

<details markdown="1">
<summary>命令行参数 · autoflow-run</summary>

配置位置为命令行。表中默认值是解析器的初值；没有显式覆盖时，由应用加载配置。实现位置为 `autoflow/cli.py`。

| 参数 | 类型或取值 | 解析器默认 | 含义 |
| --- | --- | --- | --- |
| `-h` / `--help` | 开关 | — | show this help message and exit |
| `inputs` | string | 未覆盖 | 输入文件或目录，可提供多个病例。 |
| `--config-dir` | string | 未覆盖 | 模块 JSON 配置目录；显式提供的参数可覆盖模块默认值。 |
| `--output-dir` | string | 未覆盖 | 每个病例结果目录的上级路径，CLI 相对路径从运行命令的目录解析。 |
| `--dual-venc-mode` | lv、hv、dv | 未覆盖 | 双 VENC H5 选用 LV、HV 或 DV 工作速度场。 |
| `--import-planes` / `--reuse-planes` | string | 未覆盖 | Import plane positions and normals from JSON, or per-case plane_positions.json files. Saved contours and measurements are ignored. |
| `--add-plane` | 3 × float | 未覆盖 | Place a free plane at this center in mm, normal to LR. Repeat for multiple planes. |
| `--add-plane-with-normal` | 6 × float | 未覆盖 | Place a free plane with an explicit normal. Repeat or combine with --add-plane. |
| `--plane-coordinates` | local、world | `"local"` | Coordinate system for explicit plane centers in mm (default: local). |
| `--plane-import-mode` | world、local、path_relative | 未覆盖 | 选择世界坐标、局部坐标或目标中心线上的相对位置映射。 |
| `--export-planes` | string | 未覆盖 | 切面坐标 JSON 的输出位置；批量病例使用目录。 |
| `--skip-derived` | 开关 | `false` | 跳过可选的衍生指标及其导出。 |
| `--skip-wss` | 开关 | `false` | 跳过壁面剪切应力计算。 |
| `--skip-tke` | 开关 | `false` | 跳过湍流动能计算。 |
| `--skip-pressure-gradient` | 开关 | `false` | 跳过压力梯度、相对压力与相应压降输出。 |
| `--skip-plane-metrics` | 开关 | `false` | 跳过基本切面定量及相应导出，依赖它们的分析也受影响。 |
| `--single-thread` | 开关 | 未覆盖 | Disable parallel plane metric calculation. |
| `--plane-metric-worker-limit` | int | 未覆盖 | 自动并行时允许的最大进程数；0 表示按可用逻辑 CPU 数决定。 |
| `--correction` | 开关 | `false` | 准备校正、适用的解缠与双 VENC 融合、去噪及 PC-MRA。此组合在命令行的默认解缠方法为 lap4D。 |
| `--generate-pcmra` | 开关 | 未覆盖 | 从当前工作速度与幅度生成 PC-MRA。 |
| `--noise-removal` / `--no-noise-removal` | 开关 | 未覆盖 | Filter only PC-MRA display; enabled by default. Preserve magnitude, velocity and measurement ROI. |
| `--noise-removal-method` | magnitude_temporal、magnitude_local_velocity | 未覆盖 | 选择 PC-MRA 显示用的去噪方法。 |
| `--noise-magnitude-fraction` | float | 未覆盖 | 以时间平均幅度的全局最大值为基准设幅度下限，调低会保留更多低信号体素。 |
| `--noise-velocity-std-max` | float | 未覆盖 | 时间速度标准差上限占最大标准差的比例，仅时间幅度法使用。0 关闭此条件。 |
| `--noise-local-magnitude-ratio` | float | 未覆盖 | 局部幅度与邻域参考幅度的比值阈值；低于或等于该比例的体素进入局部剔除判断。 |
| `--noise-local-sigma-mm` | float | 未覆盖 | 生成局部参考幅度的高斯核标准差（mm），越大则参考区域越宽。 |
| `--noise-velocity-gate` / `--no-noise-velocity-gate` | 开关 | 未覆盖 | Require sufficient VENC-normalized speed for additional local rejection; default on. |
| `--noise-velocity-percentile` | float | 未覆盖 | 在心动周期上计算归一化速度的第几个百分位。90 表示 P90。 |
| `--noise-velocity-threshold` | float | 未覆盖 | 局部判定使用的无量纲速度门限；所选速度百分位严格超过该值才满足速度条件。 |
| `--bgc` | 开关 | 未覆盖 | 在适用输入上启用传统背景相位校正；复数 H5 的联合预处理另按数据可用性执行。 |
| `--bgc-method` | msac、wrls_arto | 未覆盖 | 选择传统背景相位拟合方法。 |
| `--bgc-fit-order` / `--background-phase-fit-order` | int | 未覆盖 | Polynomial fit order used by MSAC background phase correction when --bgc is enabled. |
| `--bgc-threshold` / `--background-phase-threshold` | float | 未覆盖 | MSAC threshold in venc units for background phase correction when --bgc is enabled. |
| `--bgc-wrls-lambda` | float | 未覆盖 | WRLS + ARTO 的正则化强度。 |
| `--bgc-wrls-magnitude-threshold` | float | 未覆盖 | 参考幅度掩膜阈值，以参考幅度的相对比例表示。 |
| `--bgc-wrls-mid-fov-fraction` | float | 未覆盖 | 初始化静态组织范围时，在两个面内方向保留的中央视野比例。 |
| `--bgc-wrls-mid-slice-fraction` | float | 未覆盖 | 初始化时沿层方向保留的中央范围比例。 |
| `--bgc-wrls-arto-iterations` | int | 未覆盖 | 排除离群样本并重新拟合的次数。 |
| `--bgc-wrls-tau` | float | 未覆盖 | 相对于中央高斯标准差的离群排除宽度。 |
| `--bgc-wrls-delta` | float | 未覆盖 | 用于判别侧峰与中央峰分离的最小间隔。 |
| `--bgc-wrls-central-probability` | float | 未覆盖 | 将中央高斯分量视为有效背景的最小先验概率。 |
| `--bgc-wrls-fista-iterations` | int | 未覆盖 | 每轮用 FISTA 求解拟合问题的迭代数。 |
| `--bgc-wrls-gmm-iterations` | int | 未覆盖 | 每次 ARTO 中拟合高斯混合模型的 EM 最大迭代数。 |
| `--dual-venc-ratio1` | float | 未覆盖 | 调节低、高编码速度差触发 ±2 倍低 VENC 补偿的区间宽度。0 使用 1 至 3 倍低 VENC 的基准窗口。 |
| `--dual-venc-ratio2` | float | 未覆盖 | 调节触发 ±4 倍低 VENC 补偿的区间宽度。0 使用 3 至 5 倍低 VENC 的基准窗口。 |
| `--force-recompute-corr` | 开关 | `false` | 忽略可复用的背景校正缓存，重新拟合。 |
| `--no-cache-write` | 开关 | 未覆盖 | Do not write newly computed correction or automatic-segmentation caches back to the input H5 (useful for read-only benchmarks). |
| `--dicom-backend` | dicom2h5 | 未覆盖 | 选择把 DICOM 序列组装为可分析速度场的转换后端。 |
| `--dicom-h5-dir` | string | 未覆盖 | 指定 DICOM 转换生成的 H5 保存目录。 |
| `--path-smoothing` | radius_adaptive、savgol、none | 未覆盖 | 选择局部半径自适应平滑、传统 Savitzky–Golay 或关闭。 |
| `--path-smoothing-radius-factor` | float | 未覆盖 | 平滑半窗口用局部管腔半径的倍数表示。 |
| `--path-smoothing-max-displacement-ratio` | float | 未覆盖 | 拟合点允许移动的最大距离占局部半径的比例。 |
| `--path-smoothing-step-mm` | float | 未覆盖 | 拟合前中心线按弧长重新采样的间距（mm）。 |
| `--path-smoothing-radius-sigma-mm` | float | 未覆盖 | 沿路径平滑局部半径的高斯标准差（mm）。 |
| `--path-smoothing-backend` | auto、cpu、gpu | 未覆盖 | 选择中心线拟合的 CPU、GPU 或自动策略。 |
| `--plane-mode` | by_label、uniform、fixed_step、count、distance、anchored_offset | 未覆盖 | 按标签方案布面或沿路径按指定数目、间距与锚点生成。 |
| `--plane-config` | string | 未覆盖 | 提供按标签布面的完整方案 JSON；在方案中省略的标签不布面。 |
| `--plane-count` | int | 未覆盖 | 路径上请求的切面数量；支持的模式中 −1 表示使用所有可用位置。 |
| `--plane-anchor` | start、center、end、junction | 未覆盖 | 放置切面的起算位置，可选路径起点、中点、终点或分叉。 |
| `--plane-direction` | toward_start、toward_end、both | 未覆盖 | 从锚点朝路径起点、终点或两侧放置。 |
| `--plane-spacing-mode` | distance、fraction | 未覆盖 | 间隔按实际距离或可用路径长度的比例表示。 |
| `--plane-spacing-ratio` | float | 未覆盖 | 相邻位置间隔占可用路径长度的比例。 |
| `--segmentation-filter` | 开关 | 未覆盖 | 要求布面位置具有相容的分割支持。 |
| `--no-segmentation-filter` | 开关 | 未覆盖 | Disable topology-aware segmentation path filtering. |
| `--fov-boundary-max-fraction` | float | 未覆盖 | 外轮廓接触视野边缘的比例达到此值时发出警告；按可见 ROI 计算。 |
| `--no-fov-boundary-filter` | 开关 | 未覆盖 | Disable the FOV contact warning for generated planes. |
| `--plane-offset-mm` | float | 未覆盖 | 从参考分叉沿目标路径移动的距离（mm）。 |
| `--plane-by-distance` | 开关 | 未覆盖 | Deprecated compatibility flag. Equivalent to --plane-mode distance. |
| `--cross-section-dist` | float | 未覆盖 | 相邻切面沿路径的距离（mm）。 |
| `--start-dist` | float | 未覆盖 | 从路径起始端裁去的距离（mm）。 |
| `--end-dist` | float | 未覆盖 | 从路径末端裁去的距离（mm）。 |
| `--remove-small-cc` | 开关 | `false` | 开启后按连通分量的体积规则保留血管。 |
| `--min-cc-volume` | float | 未覆盖 | 绝对体积筛选使用的最小连通分量体积（mm³）。 |
| `--cc-filter-mode` | absolute、relative、hybrid、largest | 未覆盖 | 选择绝对体积、相对体积、两者组合或只保留最大连通分量。 |
| `--cc-rel-min-ratio` | float | 未覆盖 | 相对于最大分量的最小体积比例。 |
| `--graph-connectivity` | 6、26 | 未覆盖 | 6 只连接共享面的体素；26 还连接共享边或角的体素。 |
| `--junction-cluster-cleanup` | 开关 | 未覆盖 | 把符合条件的紧密分叉簇简化，减少局部冗余小环。 |
| `--no-junction-cluster-cleanup` | 开关 | 未覆盖 | Disable compact junction-cluster routing. |
| `--junction-cluster-max-extent-voxels` | float | 未覆盖 | 可简化簇沿各轴允许的最大跨度（体素），0 取消此上限。 |
| `--junction-cluster-min-cycle-rank` | int | 未覆盖 | 触发分叉簇简化所需的最小独立环数。 |
| `--cycle-flow-threshold` | float | 未覆盖 | 环路候选路径的 Flow-C 一致性门限，低于门限的候选可被删除。 |
| `--cycle-preserve-connectivity` | 开关 | 未覆盖 | 清环时保护连通性及标签覆盖。 |
| `--no-cycle-preserve-connectivity` | 开关 | 未覆盖 | Allow Flow filtering to split or erase components and eliminate labels; unknown-label edges remain outside filtering. |
| `--min-edge-points` / `--min-edge-count` | int | 未覆盖 | Minimum retained graph-edge count in a terminal branch (default: 10, removes up to 9 edges); 0 or 1 disables pruning. |
| `--seed-ratio` | float | 未覆盖 | 随机比例播种时申请的种子占有效体素的比例。 |
| `--tube-radius` | float | 未覆盖 | 配置存储管状轨迹的物理半径（mm）。三维流线界面的 Tube diameter 按体素直径输入。 |
| `--pressure-method` | ppe、ste、least_squares | 未覆盖 | 选择从速度场估计相对压力的算法。 |
| `--autoseg` | 开关 | `false` | 对适用的标准速度输入启用独立自动分割。 |
| `--autoseg-backend` | nnUNet4D | 未覆盖 | 选择自动分割后端；可用性取决于模型与运行环境。 |
| `--autoseg-model` | string | 未覆盖 | 选用与输入和目标解剖相符的已安装分割模型。 |
| `--autoseg-checkpoint` | string | 未覆盖 | 选择要加载的模型权重文件。 |
| `--autoseg-folds` | string | 未覆盖 | 指定参与预测的模型折，多折可组合多个预测。 |
| `--autoseg-device` | string | 未覆盖 | 选择推理设备；多 GPU 的数量和编号按当前后端支持填写。 |
| `--joint-inference-engine` | enum | `tensorrt-fp16` | 复数 H5 联合分割和背景校正默认使用 TensorRT FP16。也可选 `tensorrt-fp32` 或 `pytorch`。两种 TensorRT 精度分别编译和缓存。 |
| `--autoseg-prediction-mode` | all、peak_pcmra | 未覆盖 | 预测全部期相，或仅用峰值 PC-MRA 期相。 |
| `--autoseg-gpu-memory-limit-gb` | float | 未覆盖 | 每张 GPU 的推理显存预算（GB）。 |
| `--autoseg-ram-memory-limit-gb` | float | 未覆盖 | 推理作业主机内存预算（GB）。 |
| `--autoseg-label-map` | string | 未覆盖 | 将模型输出类别映射到工作区解剖标签。 |
| `--force-recompute-seg` | 开关 | `false` | 跳过已有模型分割缓存并重新生成。 |
| `--ignore-embedded-segmentation` | 开关 | `false` | 忽略文件自带分割，以便显式导入或重算掩膜。 |
| `--segmentation-only` | 开关 | `false` | 得到分割后结束，跳过几何生成、血流测量和视频。 |
| `--phase-unwrap-method` | none、gc3D、lap4D、nprs、pudip、gust | 未覆盖 | 指定解缠算法；不同算法需要的输入和后端见预处理步骤。 |
| `--phase-unwrap-mask` | auto、none、segmask、pcmra_std、pcmra_mean | 未覆盖 | 选择解缠区域或初始化来源；全体积、分割等选项取决于输入与当前掩膜。 |
| `--phase-unwrap-device` | auto、cpu、cuda | 未覆盖 | 选择算法执行设备；Auto 自动选择可用后端。 |
| `--with` | string | 未覆盖 | 要计算的可选指标系列，可用值见该接口的选项说明。 |
| `--video` | string | 未覆盖 | 要导出的视频系列。 |
| `--fps` | int | 未覆盖 | 导出视频每秒编码的帧数。 |
| `--plane-rotation-frames` | int | 未覆盖 | 切面旋转视频使用的帧数。 |
| `--camera-view` | string | 未覆盖 | 设定视频起始观察方向。 |
| `--camera-distance-scale` | float | 未覆盖 | 缩放相机距场景的距离，影响构图。 |
| `--rotate-dynamic-video` | 开关 | 未覆盖 | 导出动态视频时绕场景旋转相机。 |
| `--no-rotate-dynamic-video` | 开关 | 未覆盖 | Disable dynamic video rotation. |
| `--dynamic-rotation-frames` | int | 未覆盖 | 动态视频旋转一圈使用的帧数。 |
| `--dynamic-time-repeat` | int | 未覆盖 | 旋转过程中重复心动周期的次数。 |
| `--dynamic-rotation-elevation-deg` | float | 未覆盖 | 动态旋转时的相机仰角（度）。 |
| `--add-plane-idx` | 开关 | `false` | Annotate plane indices in the plane video. |
| `--add-path-idx` | 开关 | 未覆盖 | 在切面视频标注对应路径编号。 |
| `--no-path-idx` | 开关 | 未覆盖 | Disable path index annotations in the plane video. |

</details>
<details markdown="1">
<summary>Python API 参数 · AutoFlowConfig</summary>

| 字段 | 类型 | 类默认值 | 配置位置 | 含义 | 实现位置 |
| --- | --- | --- | --- | --- | --- |
| `inputs` | Sequence[str] | `[]` | `AutoFlowConfig` | 输入文件或目录，可提供多个病例。 | `autoflow/processing.py` |
| `config_dir` | Optional[str] | `null` | `AutoFlowConfig` | 模块 JSON 配置目录；显式提供的参数可覆盖模块默认值。 | `autoflow/processing.py` |
| `output_dir` | str | `"./results"` | `AutoFlowConfig`; `batch.output_dir` | 每个病例结果目录的上级路径，CLI 相对路径从运行命令的目录解析。 | `autoflow/processing.py` |
| `skip_derived` | bool | `false` | `AutoFlowConfig`; `batch.skip_derived` | 跳过可选的衍生指标及其导出。 | `autoflow/processing.py` |
| `skip_wss` | bool | `false` | `AutoFlowConfig`; `batch.skip_wss` | 跳过壁面剪切应力计算。 | `autoflow/processing.py` |
| `skip_tke` | bool | `false` | `AutoFlowConfig`; `batch.skip_tke` | 跳过湍流动能计算。 | `autoflow/processing.py` |
| `skip_pressure_gradient` | bool | `false` | `AutoFlowConfig`; `batch.skip_pressure_gradient` | 跳过压力梯度、相对压力与相应压降输出。 | `autoflow/processing.py` |
| `skip_plane_metrics` | bool | `false` | `AutoFlowConfig`; `batch.skip_plane_metrics` | 跳过基本切面定量及相应导出，依赖它们的分析也受影响。 | `autoflow/processing.py` |
| `use_multithread` | bool | `true` | `AutoFlowConfig`; `batch.use_multithread` | 基本切面测量采用自动并行调度，较小工作量可串行完成。 | `autoflow/algorithms/metrics/planes.py` |
| `reuse_planes` | str | `""` | `AutoFlowConfig`; `batch.reuse_planes` | 指定切面坐标 JSON 或包含病例坐标的目录，由目标病例重新计算测量。 | `autoflow/processing.py` |
| `plane_import_mode` | str | `"world"` | `AutoFlowConfig` | 选择世界坐标、局部坐标或目标中心线上的相对位置映射。 | `autoflow/processing.py` |
| `export_planes` | str | `""` | `AutoFlowConfig` | 切面坐标 JSON 的输出位置；批量病例使用目录。 | `autoflow/processing.py` |
| `background_phase_correction` | bool | `false` | `AutoFlowConfig`; `loader.background_phase_correction.enabled` | 在适用输入上启用传统背景相位校正；复数 H5 的联合预处理另按数据可用性执行。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_method` | str | `"wrls_arto"` | `AutoFlowConfig`; `loader.background_phase_correction.method` | 选择传统背景相位拟合方法。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_corr_fit_order` | int | `3` | `AutoFlowConfig`; `loader.background_phase_correction.corr_fit_order` | 背景相位空间拟合的多项式阶数，升高可描述更弯曲的场。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_threshold` | float | `0.2` | `AutoFlowConfig`; `loader.background_phase_correction.threshold` | MSAC 判断残差内点的阈值。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_wrls_lambda` | float | `5.0` | `AutoFlowConfig`; `loader.background_phase_correction.wrls_lambda` | WRLS + ARTO 的正则化强度。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_wrls_magnitude_threshold` | float | `0.04` | `AutoFlowConfig`; `loader.background_phase_correction.wrls_magnitude_threshold` | 参考幅度掩膜阈值，以参考幅度的相对比例表示。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_wrls_mid_fov_fraction` | float | `0.5` | `AutoFlowConfig`; `loader.background_phase_correction.wrls_mid_fov_fraction` | 初始化静态组织范围时，在两个面内方向保留的中央视野比例。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_wrls_mid_slice_fraction` | float | `0.65` | `AutoFlowConfig`; `loader.background_phase_correction.wrls_mid_slice_fraction` | 初始化时沿层方向保留的中央范围比例。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_wrls_arto_iterations` | int | `4` | `AutoFlowConfig`; `loader.background_phase_correction.wrls_arto_iterations` | 排除离群样本并重新拟合的次数。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_wrls_tau` | float | `3.0` | `AutoFlowConfig`; `loader.background_phase_correction.wrls_tau` | 相对于中央高斯标准差的离群排除宽度。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_wrls_delta` | float | `2.0` | `AutoFlowConfig`; `loader.background_phase_correction.wrls_delta` | 用于判别侧峰与中央峰分离的最小间隔。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_wrls_central_probability` | float | `0.5` | `AutoFlowConfig`; `loader.background_phase_correction.wrls_central_probability` | 将中央高斯分量视为有效背景的最小先验概率。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_wrls_fista_iterations` | int | `5000` | `AutoFlowConfig`; `loader.background_phase_correction.wrls_fista_iterations` | 每轮用 FISTA 求解拟合问题的迭代数。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_wrls_gmm_iterations` | int | `1000` | `AutoFlowConfig`; `loader.background_phase_correction.wrls_gmm_iterations` | 每次 ARTO 中拟合高斯混合模型的 EM 最大迭代数。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `dual_venc_ratio1` | float | `0.0` | `AutoFlowConfig`; `loader.background_phase_correction.dual_venc_ratio1` | 调节低、高编码速度差触发 ±2 倍低 VENC 补偿的区间宽度。0 使用 1 至 3 倍低 VENC 的基准窗口。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `dual_venc_ratio2` | float | `0.0` | `AutoFlowConfig`; `loader.background_phase_correction.dual_venc_ratio2` | 调节触发 ±4 倍低 VENC 补偿的区间宽度。0 使用 3 至 5 倍低 VENC 的基准窗口。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `force_recompute_corr` | bool | `false` | `AutoFlowConfig`; `loader.background_phase_correction.force_recompute` | 忽略可复用的背景校正缓存，重新拟合。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `background_phase_write_cache` | bool | `true` | `AutoFlowConfig`; `loader.background_phase_correction.write_cache` | 写出新生成的背景校正供后续复用。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `dicom_backend` | str | `"dicom2h5"` | `AutoFlowConfig`; `loader.dicom_backend` | 选择把 DICOM 序列组装为可分析速度场的转换后端。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `dicom_h5_dir` | str | `""` | `AutoFlowConfig`; `loader.dicom_h5_dir` | 指定 DICOM 转换生成的 H5 保存目录。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `ignore_embedded_segmentation` | bool | `false` | `AutoFlowConfig`; `loader.ignore_embedded_segmentation` | 忽略文件自带分割，以便显式导入或重算掩膜。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/inputs.py; autoflow/algorithms/dicom_conversion.py; autoflow/algorithms/phase_correction.py` |
| `phase_unwrap_enabled` | bool | `false` | `AutoFlowConfig`; `phase_unwrapping.enabled` | 启用所选的相位解缠算法。 | `autoflow/algorithms/phase_unwrapping/engine.py` |
| `phase_unwrap_method` | str | `"none"` | `AutoFlowConfig`; `phase_unwrapping.method` | 指定解缠算法；不同算法需要的输入和后端见预处理步骤。 | `autoflow/algorithms/phase_unwrapping/engine.py` |
| `phase_unwrap_mask` | str | `"auto"` | `AutoFlowConfig`; `phase_unwrapping.mask_source` | 选择解缠区域或初始化来源；全体积、分割等选项取决于输入与当前掩膜。 | `autoflow/algorithms/phase_unwrapping/backends.py` |
| `correction_all` | bool | `false` | `AutoFlowConfig`; `group action` | 准备校正、适用的解缠与双 VENC 融合、去噪及 PC-MRA。此组合在命令行的默认解缠方法为 lap4D。 | `autoflow/api.py`, `autoflow/processing.py` |
| `generate_pcmra` | bool | `false` | `AutoFlowConfig`; group action | 从当前工作速度与幅度生成 PC-MRA。 | `autoflow/api.py`, `autoflow/core/pipeline.py` |
| `noise_removal` | bool | `true` | `AutoFlowConfig`; `noise_removal.enabled` | 启用 PC-MRA 显示筛选，基本切面测量另有独立设置。 | `autoflow/api.py`, `autoflow/processing.py` |
| `noise_removal_method` | str | `"magnitude_temporal"` | `AutoFlowConfig`; `noise_removal.method` | 选择 PC-MRA 显示用的去噪方法。 | `autoflow/api.py`, `autoflow/processing.py` |
| `noise_magnitude_fraction` | float | `0.05` | `AutoFlowConfig`; `noise_removal.magnitude_fraction` | 以时间平均幅度的全局最大值为基准设幅度下限，调低会保留更多低信号体素。 | `autoflow/api.py`, `autoflow/processing.py` |
| `noise_velocity_std_max` | float | `0.8` | `AutoFlowConfig`; `noise_removal.velocity_std_max` | 时间速度标准差上限占最大标准差的比例，仅时间幅度法使用。0 关闭此条件。 | `autoflow/api.py`, `autoflow/processing.py` |
| `noise_local_magnitude_ratio` | <class 'float'> | `0.75` | `AutoFlowConfig` | 局部幅度与邻域参考幅度的比值阈值；低于或等于该比例的体素进入局部剔除判断。 | `autoflow/api.py` |
| `noise_local_sigma_mm` | <class 'float'> | `2.0` | `AutoFlowConfig` | 生成局部参考幅度的高斯核标准差（mm），越大则参考区域越宽。 | `autoflow/api.py` |
| `noise_velocity_gate_enabled` | <class 'bool'> | `true` | `AutoFlowConfig` | 开启后，局部低幅度还须满足速度条件才被额外剔除。 | `autoflow/api.py` |
| `noise_velocity_percentile` | <class 'float'> | `90.0` | `AutoFlowConfig` | 在心动周期上计算归一化速度的第几个百分位。90 表示 P90。 | `autoflow/api.py` |
| `noise_velocity_threshold` | <class 'float'> | `0.1` | `AutoFlowConfig` | 局部判定使用的无量纲速度门限；所选速度百分位严格超过该值才满足速度条件。 | `autoflow/api.py` |
| `phase_unwrap_device` | str | `"auto"` | `AutoFlowConfig`; `phase_unwrapping.device` | 选择算法执行设备；Auto 自动选择可用后端。 | `autoflow/algorithms/phase_unwrapping/backends.py` |
| `phase_unwrap_tfc` | bool | `true` | `AutoFlowConfig`; `phase_unwrapping.tfc` | Temporal flow consistency option of supported traditional methods; couples recovery across cardiac phases. | `autoflow/algorithms/phase_unwrapping/engine.py` |
| `phase_unwrap_lap4d_ts` | float | `2.0` | `AutoFlowConfig`; `phase_unwrapping.lap4d_ts` | 4D 拉普拉斯解缠中的时间权重，调节时间维相对于空间维的贡献。 | `autoflow/algorithms/phase_unwrapping/laplacian.py` |
| `phase_unwrap_nprs_upsampling_factor` | int | `2` | `AutoFlowConfig`; `phase_unwrapping.nprs_upsampling_factor` | NPRS 内部上采样倍率，越大所用计算网格越密。 | `autoflow/algorithms/phase_unwrapping/nprs.py` |
| `phase_unwrap_nprs_pi_unwrap` | bool | `true` | `AutoFlowConfig`; `phase_unwrapping.nprs_pi_unwrap` | 在 NPRS 中启用 π 解缠选项。 | `autoflow/algorithms/phase_unwrapping/nprs.py` |
| `phase_unwrap_nprs_auto_crop` | bool | `true` | `AutoFlowConfig`; `phase_unwrapping.nprs_auto_crop` | 让 NPRS 按有效支持区域自动裁剪计算范围。 | `autoflow/algorithms/phase_unwrapping/nprs.py` |
| `plane_mode` | str | `"by_label"` | `AutoFlowConfig`; `planes.plane_mode` | 按标签方案布面或沿路径按指定数目、间距与锚点生成。 | `autoflow/algorithms/planes.py` |
| `plane_config` | str | `""` | `AutoFlowConfig`; `planes.label_rules_file` | 提供按标签布面的完整方案 JSON；在方案中省略的标签不布面。 | `autoflow/plane_rules.py; autoflow/api.py` |
| `plane_label_rules` | Optional[Dict[str, Any]] | `null` | `AutoFlowConfig`; `planes.label_rules` | 为各解剖标签指定路径、位置和数量的规则字典。 | `autoflow/plane_rules.py; autoflow/algorithms/landmark_planes.py` |
| `plane_count` | int | `3` | `AutoFlowConfig`; `planes.plane_count` | 路径上请求的切面数量；支持的模式中 −1 表示使用所有可用位置。 | `autoflow/algorithms/planes.py` |
| `cross_section_dist` | float | `5.0` | `AutoFlowConfig`; `planes.cross_section_distance` | 相邻切面沿路径的距离（mm）。 | `autoflow/algorithms/planes.py` |
| `start_dist` | float | `5.0` | `AutoFlowConfig`; `planes.start_distance` | 从路径起始端裁去的距离（mm）。 | `autoflow/algorithms/planes.py` |
| `end_dist` | float | `0.0` | `AutoFlowConfig`; `planes.end_distance` | 从路径末端裁去的距离（mm）。 | `autoflow/algorithms/planes.py` |
| `plane_anchor` | str | `"center"` | `AutoFlowConfig`; `planes.anchor` | 放置切面的起算位置，可选路径起点、中点、终点或分叉。 | `autoflow/algorithms/planes.py` |
| `plane_offset_mm` | float | `5.0` | `AutoFlowConfig`; `planes.anchor_offset_mm` | 从参考分叉沿目标路径移动的距离（mm）。 | `autoflow/algorithms/planes.py` |
| `plane_direction` | str | `"both"` | `AutoFlowConfig`; `planes.direction` | 从锚点朝路径起点、终点或两侧放置。 | `autoflow/algorithms/planes.py` |
| `plane_spacing_mode` | str | `"fraction"` | `AutoFlowConfig`; `planes.spacing_mode` | 间隔按实际距离或可用路径长度的比例表示。 | `autoflow/algorithms/planes.py` |
| `plane_spacing_ratio` | float | `0.25` | `AutoFlowConfig`; `planes.spacing_ratio` | 相邻位置间隔占可用路径长度的比例。 | `autoflow/algorithms/planes.py` |
| `segmentation_filter` | bool | `true` | `AutoFlowConfig`; `planes.segmentation_filter` | 要求布面位置具有相容的分割支持。 | `autoflow/algorithms/planes.py` |
| `fov_boundary_filter` | bool | `true` | `AutoFlowConfig`; `planes.fov_boundary_filter` | 当管腔轮廓接触采集视野边界时提示检查截断。 | `autoflow/algorithms/metrics/fov.py` |
| `fov_boundary_max_fraction` | float | `0.25` | `AutoFlowConfig`; `planes.fov_boundary_max_fraction` | 外轮廓接触视野边缘的比例达到此值时发出警告；按可见 ROI 计算。 | `autoflow/algorithms/metrics/fov.py` |
| `path_smoothing_method` | string | `"radius_adaptive"` | `AutoFlowConfig`; `planes.smoothing_method` | 选择局部半径自适应平滑、传统 Savitzky–Golay 或关闭。 | `autoflow/api.py`; `algorithms/path_smoothing.py` |
| `path_smoothing_radius_factor` | float | `2.0` | `AutoFlowConfig`; `planes.smoothing_radius_factor` | 平滑半窗口用局部管腔半径的倍数表示。 | `autoflow/api.py`; `algorithms/path_smoothing.py` |
| `path_smoothing_max_displacement_ratio` | float | `0.15` | `AutoFlowConfig`; `planes.smoothing_max_displacement_ratio` | 拟合点允许移动的最大距离占局部半径的比例。 | `autoflow/api.py`; `algorithms/path_smoothing.py` |
| `path_smoothing_sample_step_mm` | float | `0.5` | `AutoFlowConfig`; `planes.smoothing_sample_step_mm` | 拟合前中心线按弧长重新采样的间距（mm）。 | `autoflow/api.py`; `algorithms/path_smoothing.py` |
| `path_smoothing_radius_sigma_mm` | float | `3.0` | `AutoFlowConfig`; `planes.smoothing_radius_sigma_mm` | 沿路径平滑局部半径的高斯标准差（mm）。 | `autoflow/api.py`; `algorithms/path_smoothing.py` |
| `path_smoothing_backend` | string | `"auto"` | `AutoFlowConfig`; `planes.smoothing_backend` | 选择中心线拟合的 CPU、GPU 或自动策略。 | `autoflow/api.py`; `algorithms/path_smoothing.py` |
| `use_center_plane` | Optional[bool] | `null` | `AutoFlowConfig`; `planes.use_center_plane` | 旧版兼容字段，按所选布局切换中心切面行为。 | `autoflow/algorithms/planes.py` |
| `remove_small_cc` | bool | `true` | `AutoFlowConfig`; `skeleton.remove_small_cc` | 开启后按连通分量的体积规则保留血管。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |
| `special_merge_radius_mm` | float | `1.5` | `AutoFlowConfig`; `skeleton.special_merge_radius_mm` | 特殊接触标签在骨架合并时使用的物理邻域半径（mm）。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |
| `special_contact_labels` | Sequence[str] | `["BCT","LCarotid","LSA","HA","SMA","LRA","RRA"]` | `AutoFlowConfig`; `skeleton.special_contact_labels` | 使用特殊接触处理的解剖标签名单。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |
| `min_cc_volume` | float | `200.0` | `AutoFlowConfig`; `skeleton.min_cc_volume_mm3` | 绝对体积筛选使用的最小连通分量体积（mm³）。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |
| `cc_filter_mode` | str | `"absolute"` | `AutoFlowConfig`; `skeleton.cc_filter_mode` | 选择绝对体积、相对体积、两者组合或只保留最大连通分量。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |
| `cc_rel_min_ratio` | float | `0.1` | `AutoFlowConfig`; `skeleton.cc_rel_min_ratio` | 相对于最大分量的最小体积比例。 | `autoflow/algorithms/preprocess.py; autoflow/algorithms/skeleton.py` |
| `min_edge_points` | int | `10` | `AutoFlowConfig`; `skeleton.min_edge_points` | 末端小分支的边数门限；调大之前检查需要保留的短分支。 | `autoflow/algorithms/graph.py` |
| `graph_connectivity` | int enum: 6, 26 | `26` | `AutoFlowConfig`; `skeleton.graph_connectivity` | 6 只连接共享面的体素；26 还连接共享边或角的体素。 | `autoflow/algorithms/graph.py` |
| `cycle_flow_threshold` | float | `0.25` | `AutoFlowConfig`; `skeleton.cycle_flow_threshold` | 环路候选路径的 Flow-C 一致性门限，低于门限的候选可被删除。 | `autoflow/algorithms/graph_cycles.py` |
| `cycle_preserve_connectivity` | bool | `true` | `AutoFlowConfig`; `skeleton.cycle_preserve_connectivity` | 清环时保护连通性及标签覆盖。 | same |
| `junction_cluster_enabled` | bool | `true` | `AutoFlowConfig`; `skeleton.junction_cluster_enabled` | 把符合条件的紧密分叉簇简化，减少局部冗余小环。 | `autoflow/algorithms/graph_junctions.py` |
| `junction_cluster_max_extent_voxels` | float | `0.0` | `AutoFlowConfig`; `skeleton.junction_cluster_max_extent_voxels` | 可简化簇沿各轴允许的最大跨度（体素），0 取消此上限。 | `autoflow/algorithms/graph_junctions.py` |
| `junction_cluster_min_cycle_rank` | int | `2` | `AutoFlowConfig`; `skeleton.junction_cluster_min_cycle_rank` | 触发分叉簇简化所需的最小独立环数。 | `autoflow/algorithms/graph_junctions.py` |
| `seed_ratio` | float | `0.1` | `AutoFlowConfig`; `streamlines.seed_ratio` | 随机比例播种时申请的种子占有效体素的比例。 | `autoflow/algorithms/streamlines.py` |
| `max_steps` | int | `200` | `AutoFlowConfig`; `streamlines.max_steps` | 单条轨迹允许的最大积分步数。 | `autoflow/algorithms/streamlines.py` |
| `min_seeds` | int | `50` | `AutoFlowConfig`; `streamlines.min_seeds` | 按比例播种时的最低请求数，受可用区域限制。 | `autoflow/algorithms/streamlines.py` |
| `pathline_seed_ratio` | float | `0.2` | `AutoFlowConfig`; `pathlines.seed_ratio` | 随机比例播种时申请的种子占有效体素的比例。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `pathline_max_steps` | int | `200` | `AutoFlowConfig`; `pathlines.max_steps` | 单条轨迹允许的最大积分步数。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `pathline_min_seeds` | int | `50` | `AutoFlowConfig`; `pathlines.min_seeds` | 按比例播种时的最低请求数，受可用区域限制。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `pathline_seed_mode` | str | `"fixed"` | `AutoFlowConfig`; `pathlines.seed_mode` | 随机播种时使用固定数量或有效体素的比例。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `pathline_max_seeds` | int | `250` | `AutoFlowConfig`; `pathlines.seed_count` | 按所选路径线采样模式设置种子数或上限。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `pathline_terminal_speed` | float | `0.0` | `AutoFlowConfig`; `pathlines.terminal_speed` | 积分停止的速度门限（m/s）。路径线设 0 有利于保留速度变号前后的运动。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `pathline_rng_seed` | int | `0` | `AutoFlowConfig`; `pathlines.rng_seed` | 随机采样种子；相同值便于复现相同的起点。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `pathline_tube_radius` | float | `0.25` | `AutoFlowConfig`; `pathlines.tube_radius` | 切面播种的路径线显示半径（mm）。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `terminal_speed` | float | `0.01` | `AutoFlowConfig`; `streamlines.terminal_speed` | 积分停止的速度门限（m/s）。路径线设 0 有利于保留速度变号前后的运动。 | `autoflow/algorithms/streamlines.py` |
| `rng_seed` | int | `0` | `AutoFlowConfig`; `streamlines.rng_seed` | 随机采样种子；相同值便于复现相同的起点。 | `autoflow/algorithms/streamlines.py` |
| `tube_radius` | float | `0.05` | `AutoFlowConfig`; `streamlines.tube_radius` | 配置存储管状轨迹的物理半径（mm）。三维流线界面的 Tube diameter 按体素直径输入。 | `autoflow/algorithms/streamlines.py` |
| `pathline_color` | Optional[str] | `null` | `AutoFlowConfig`; `pathlines.color` | 固定颜色模式的显示颜色。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `plane_pathline_color` | Optional[str] | `null` | `AutoFlowConfig` | 指定切面播种的粒子路径线颜色。 | `autoflow/processing.py` |
| `pathline_color_mode` | str | `"uniform"` | `AutoFlowConfig`; `pathlines.color_mode` | 根据切面、血管组、速度、粒子年龄或方向等规则着色。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `pathline_temporal_cache_mb` | float | `512.0` | `AutoFlowConfig`; `pathlines.temporal_cache_mb` | 路径线时序速度场准备的缓存预算（MiB）。 | `autoflow/algorithms/streamlines.py; autoflow/ui/app.py` |
| `pressure_method` | str | `"ppe"` | `AutoFlowConfig`; `pressure_gradient.method` | 选择从速度场估计相对压力的算法。 | `autoflow/algorithms/metrics/pressure.py` |
| `autoseg` | bool | `false` | `AutoFlowConfig` | 对适用的标准速度输入启用独立自动分割。 | `autoflow/processing.py` |
| `autoseg_backend` | str | `"nnUNet4D"` | `AutoFlowConfig`; `segmentation.auto_backend` | 选择自动分割后端；可用性取决于模型与运行环境。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `autoseg_model` | str | `"auto"` | `AutoFlowConfig`; `segmentation.auto_model` | 选用与输入和目标解剖相符的已安装分割模型。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `autoseg_checkpoint` | str | `"auto"` | `AutoFlowConfig`; `segmentation.auto_checkpoint` | 选择要加载的模型权重文件。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `autoseg_folds` | str | `"single"` | `AutoFlowConfig`; `segmentation.auto_folds` | 指定参与预测的模型折，多折可组合多个预测。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `autoseg_device` | str | `"auto"` | `AutoFlowConfig`; `segmentation.auto_device` | 选择推理设备；多 GPU 的数量和编号按当前后端支持填写。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `autoseg_prediction_mode` | str | `"all"` | `segmentation.auto_prediction_mode` | 预测全部期相，或仅用峰值 PC-MRA 期相。 | `prediction_policy.py; nnunet_grouped.py` |
| `autoseg_gpu_memory_limit_gb` | float | `24.0` | `segmentation.auto_gpu_memory_limit_gb` | 每张 GPU 的推理显存预算（GB）。 | `cuda_budget.py; ram_budget.py` |
| `autoseg_ram_memory_limit_gb` | float | `64.0` | `segmentation.auto_ram_memory_limit_gb` | 推理作业主机内存预算（GB）。 | `ram_budget.py; shared_worker.py` |
| `autoseg_label_map` | str | `""` | `AutoFlowConfig`; `segmentation.auto_label_map` | 将模型输出类别映射到工作区解剖标签。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `force_recompute_seg` | bool | `false` | `AutoFlowConfig`; `segmentation.force_recompute_auto_cache` | 跳过已有模型分割缓存并重新生成。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `write_segmentation_cache` | bool | `true` | `AutoFlowConfig`; `segmentation.write_auto_cache` | 把模型生成的分割写入缓存。 | `autoflow/algorithms/segmentation/nnunet_static.py; autoflow/ui/segmentation.py` |
| `segmentation_only` | bool | `false` | `AutoFlowConfig` | 得到分割后结束，跳过几何生成、血流测量和视频。 | `autoflow/processing.py` |
| `requested_metrics` | Sequence[str] | `[]` | `AutoFlowConfig` | 要计算的可选指标系列，可用值见该接口的选项说明。 | `autoflow/processing.py` |
| `requested_videos` | Sequence[str] | `[]` | `AutoFlowConfig` | 要导出的视频系列。 | `autoflow/processing.py` |
| `fps` | int | `12` | `AutoFlowConfig`; `video_exporting.fps` | 导出视频每秒编码的帧数。 | `autoflow/rendering/videos.py` |
| `plane_rotation_frames` | int | `180` | `AutoFlowConfig`; `video_exporting.plane_rotation_frames` | 切面旋转视频使用的帧数。 | `autoflow/rendering/videos.py` |
| `make_plane_video` | bool | `false` | `AutoFlowConfig`; `video_exporting.make_plane_video` | 输出测量切面视频。 | `autoflow/rendering/videos.py` |
| `make_wss_video` | bool | `false` | `AutoFlowConfig`; `video_exporting.make_wss_video` | 输出可用的壁面剪切应力视频。 | `autoflow/rendering/videos.py` |
| `make_pressure_gradient_video` | bool | `false` | `AutoFlowConfig`; `video_exporting.make_pressure_gradient_video` | 输出可用的压力梯度视频。 | `autoflow/rendering/videos.py` |
| `make_streamlines_video` | bool | `false` | `AutoFlowConfig`; `video_exporting.make_streamlines_video` | 输出瞬时流线视频。 | `autoflow/rendering/videos.py` |
| `make_tke_video` | bool | `false` | `AutoFlowConfig`; `video_exporting.make_tke_video` | 输出输入支持的湍流动能视频。 | `autoflow/rendering/videos.py` |
| `camera_view` | str | `"right"` | `AutoFlowConfig`; `video_exporting.camera_view` | 设定视频起始观察方向。 | `autoflow/rendering/videos.py` |
| `camera_distance_scale` | float | `1.5` | `AutoFlowConfig`; `video_exporting.camera_distance_scale` | 缩放相机距场景的距离，影响构图。 | `autoflow/rendering/videos.py` |
| `rotate_dynamic_video` | bool | `true` | `AutoFlowConfig`; `video_exporting.rotate_dynamic_video` | 导出动态视频时绕场景旋转相机。 | `autoflow/rendering/videos.py` |
| `dynamic_rotation_frames` | int | `180` | `AutoFlowConfig`; `video_exporting.dynamic_rotation_frames` | 动态视频旋转一圈使用的帧数。 | `autoflow/rendering/videos.py` |
| `dynamic_rotation_elevation_deg` | Optional[float] | `10.0` | `AutoFlowConfig`; `video_exporting.dynamic_rotation_elevation_deg` | 动态旋转时的相机仰角（度）。 | `autoflow/rendering/videos.py` |
| `dynamic_time_repeat` | int | `3` | `AutoFlowConfig`; `video_exporting.dynamic_time_repeat` | 旋转过程中重复心动周期的次数。 | `autoflow/rendering/videos.py` |
| `add_plane_idx` | bool | `true` | `AutoFlowConfig`; `video_exporting.add_plane_idx` | 在切面视频标注切面编号。 | `autoflow/rendering/videos.py` |
| `add_path_idx` | bool | `false` | `AutoFlowConfig`; `video_exporting.add_path_idx` | 在切面视频标注对应路径编号。 | `autoflow/rendering/videos.py` |
| `plane_video_cfg` | Dict[str, Any] | `{"show_skeleton":true,"skeleton_point_size":10.0,"label":{"prefix":"planeidx=","font_size":28,"text_color":"black","shape_color":"yellow","shape_opacity":0.85},"default":{"skeleton_color":"","plane_size":null,"plane_color":"yellow","plane_opacity":0.75},"groups":{}}` | `AutoFlowConfig`; `video_exporting.plane_video` | 单独覆盖切面视频的骨架、文字和切面显示设置。 | `autoflow/rendering/videos.py` |
| `window_size` | Tuple[int, int] | `[1600,1200]` | `AutoFlowConfig`; `video_exporting.window_size` | 导出视频画面的宽、高（像素）。 | `autoflow/rendering/videos.py` |
| `render_background_color` | str | `"#1d2025"` | `AutoFlowConfig`; `ui.background_color` | 三维视图与视频的背景色，可用颜色名或十六进制 RGB。 | `autoflow/config.py; autoflow/rendering/videos.py` |
| `shared_colorbar_show` | bool | `true` | `AutoFlowConfig`; `colorbar.show` | 控制共享色条的可见性。 | `autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `shared_colorbar_bar_cfg` | Dict[str, Any] | `{"position_x":0.47,"position_y":0.045,"height":0.12,"width":0.48,"title_font_size":14,"label_font_size":12,"vertical":false,"n_labels":2,"fmt":"%.0f","font_family":"arial","bold":false,"italic":false,"shadow":false}` | `AutoFlowConfig`; `colorbar.bar_cfg` | 色条的位置、尺寸和字体字典，字段见本阶段的 colorbar 配置。 | `autoflow/ui/viewer.py; autoflow/rendering/videos.py` |
| `wss_clim` | Tuple[float, float] | `[0.0,10.0]` | `AutoFlowConfig`; `wss.render.clim` | 颜色映射的下限与上限，null 使用自动范围。 | `autoflow/algorithms/metrics/wss.py` |
| `wss_show_scalar_bar` | bool | `true` | `AutoFlowConfig`; `wss.render.show_scalar_bar` | 是否在该物理量的图层旁显示色条。 | `autoflow/algorithms/metrics/wss.py` |
| `wss_bar_cfg` | Dict[str, Any] | `{"position_x":0.75,"position_y":0.2,"height":0.22,"width":0.05,"title_font_size":40,"label_font_size":32}` | `AutoFlowConfig`; `wss.render.bar_cfg` | 色条的位置、尺寸和字体字典，字段见本阶段的 colorbar 配置。 | `autoflow/algorithms/metrics/wss.py` |
| `tke_clim` | Tuple[float, float] | `[0.0,100.0]` | `AutoFlowConfig`; `tke.render.clim` | 颜色映射的下限与上限，null 使用自动范围。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/metrics/tke.py` |
| `tke_show_scalar_bar` | bool | `true` | `AutoFlowConfig`; `tke.render.show_scalar_bar` | 是否在该物理量的图层旁显示色条。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/metrics/tke.py` |
| `tke_bar_cfg` | Dict[str, Any] | `{"position_x":0.75,"position_y":0.2,"height":0.22,"width":0.05,"title_font_size":40,"label_font_size":32}` | `AutoFlowConfig`; `tke.render.bar_cfg` | 色条的位置、尺寸和字体字典，字段见本阶段的 colorbar 配置。 | `autoflow/algorithms/data/h5_loader.py; autoflow/algorithms/metrics/tke.py` |
| `pressure_gradient_clim` | Optional[Tuple[float, float]] | `null` | `AutoFlowConfig`; `pressure_gradient.render.clim` | 颜色映射的下限与上限，null 使用自动范围。 | `autoflow/algorithms/metrics/pressure.py` |
| `pressure_gradient_show_scalar_bar` | bool | `true` | `AutoFlowConfig`; `pressure_gradient.render.show_scalar_bar` | 是否在该物理量的图层旁显示色条。 | `autoflow/algorithms/metrics/pressure.py` |
| `pressure_gradient_bar_cfg` | Dict[str, Any] | `{"position_x":0.75,"position_y":0.2,"height":0.22,"width":0.05,"title_font_size":40,"label_font_size":32}` | `AutoFlowConfig`; `pressure_gradient.render.bar_cfg` | 色条的位置、尺寸和字体字典，字段见本阶段的 colorbar 配置。 | `autoflow/algorithms/metrics/pressure.py` |
| `relative_pressure_clim` | Optional[Tuple[float, float]] | `null` | `AutoFlowConfig`; `pressure_gradient.render.relative_pressure_clim` | 颜色映射的下限与上限，null 使用自动范围。 | `autoflow/algorithms/metrics/pressure.py` |
| `relative_pressure_show_scalar_bar` | bool | `true` | `AutoFlowConfig`; `pressure_gradient.render.relative_pressure_show_scalar_bar` | 是否在该物理量的图层旁显示色条。 | `autoflow/algorithms/metrics/pressure.py` |
| `relative_pressure_bar_cfg` | Dict[str, Any] | `{"position_x":0.75,"position_y":0.2,"height":0.22,"width":0.05,"title_font_size":40,"label_font_size":32}` | `AutoFlowConfig`; `pressure_gradient.render.relative_pressure_bar_cfg` | 色条的位置、尺寸和字体字典，字段见本阶段的 colorbar 配置。 | `autoflow/algorithms/metrics/pressure.py` |
| `streamline_clim` | Optional[Tuple[float, float]] | `null` | `AutoFlowConfig`; `streamlines.render.clim` | 颜色映射的下限与上限，null 使用自动范围。 | `autoflow/algorithms/streamlines.py` |
| `streamline_show_scalar_bar` | bool | `true` | `AutoFlowConfig`; `streamlines.render.show_scalar_bar` | 是否在该物理量的图层旁显示色条。 | `autoflow/algorithms/streamlines.py` |
| `streamline_bar_cfg` | Dict[str, Any] | `{"position_x":0.75,"position_y":0.2,"height":0.22,"width":0.05,"title_font_size":40,"label_font_size":32}` | `AutoFlowConfig`; `streamlines.render.bar_cfg` | 色条的位置、尺寸和字体字典，字段见本阶段的 colorbar 配置。 | `autoflow/algorithms/streamlines.py` |
| `phase_unwrap_backend_params` | Dict[str, Any] | `{}` | `AutoFlowConfig`; `phase_unwrapping.backend_params` | 传给所选可选解缠后端的参数字典。 | `autoflow/algorithms/phase_unwrapping/_common.py` |
| `manual_planes` | sequence of numeric sequences | `[]` | `AutoFlowConfig` | 手工切面中心及可选非零法向，按 LR、AP、FH 顺序给出。 | `autoflow/api.py; autoflow/core/pipeline.py` |
| `manual_plane_coordinates` | str | `"local"` | `AutoFlowConfig` | 手工中心坐标采用局部或世界坐标，单位 mm。 | `autoflow/plane_io.py` |
| `dual_venc_mode` | str or None | `null` | `AutoFlowConfig` | 双 VENC H5 选用 LV、HV 或 DV 工作速度场。 | `autoflow/api.py`, `autoflow/case_output.py` |
| `plane_metric_worker_limit` | int | `0` | `AutoFlowConfig`; `batch.plane_metric_worker_limit` | 自动并行时允许的最大进程数；0 表示按可用逻辑 CPU 数决定。 | `autoflow/algorithms/metrics/planes.py` |

</details>

