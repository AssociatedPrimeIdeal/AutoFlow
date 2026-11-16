"""Native nnUNet export for the recognized linear, non-region 3-D plan."""
import json
from pathlib import Path
import numpy as np


def native_labels_cuda(logits, properties, configuration, plans, dataset, device, *, ready_event=None):
    import torch
    from nnunetv2.preprocessing.resampling.default_resampling import determine_do_sep_z_and_axis
    from .model_grid_cuda import classify_model_logits_cuda
    if isinstance(dataset,str):dataset=json.loads(Path(dataset).read_text())
    manager=plans.get_label_manager(dataset)
    if manager.has_regions or tuple(logits.shape[1:])==():return None
    labels=sorted(set([0,*manager.foreground_labels]))
    if labels!=list(range(int(logits.shape[0]))):return None
    function=configuration.resampling_fn_probabilities
    kwargs=getattr(function,'keywords',{}) or {}
    base=getattr(function,'func',function)
    if (getattr(base,'__name__','')!='resample_data_or_seg_to_shape' or kwargs.get('is_seg',False)
            or kwargs.get('order',3)!=1):return None
    shape=tuple(int(x) for x in properties['shape_after_cropping_and_before_resampling'])
    if len(shape)!=3:return None
    source_spacing=list(configuration.spacing)
    native_spacing=[properties['spacing'][i] for i in plans.transpose_forward]
    if len(source_spacing)!=3:return None
    separate,_=determine_do_sep_z_and_axis(kwargs.get('force_separate_z',False),source_spacing,native_spacing,
                                         kwargs.get('separate_z_anisotropy_threshold',3))
    if separate:return None
    if torch.is_tensor(logits):dtype=logits.dtype
    else:dtype={np.dtype('float16'):torch.float16,np.dtype('float32'):torch.float32}.get(logits.dtype)
    if dtype not in {torch.float16,torch.float32}:return None
    if tuple(logits.shape[1:])==shape:
        if torch.is_tensor(logits):
            if ready_event is not None:ready_event.synchronize()
            segmentation=logits.argmax(dim=0).cpu().numpy()
        else:segmentation=logits.argmax(axis=0)
    else:
        scale=np.asarray(logits.shape[1:],float)/np.asarray(shape)
        segmentation=classify_model_logits_cuda(logits,shape,scale,.5*scale-.5,device=device,
                                                score_dtype=dtype,ready_event=ready_event)
        if segmentation is None:return None
    final=np.zeros(properties['shape_before_cropping'],dtype=np.uint8 if len(labels)<255 else np.uint16)
    bbox=properties['bbox_used_for_cropping'];final[tuple(slice(int(a),int(b)) for a,b in bbox)]=segmentation
    return final.transpose(plans.transpose_backward)


def export_native_cuda(logits, properties, configuration, plans, dataset, output, *, device, ready_event=None):
    final=native_labels_cuda(logits,properties,configuration,plans,dataset,device,ready_event=ready_event)
    if final is None:return False
    if isinstance(dataset,str):dataset=json.loads(Path(dataset).read_text())
    plans.image_reader_writer_class().write_seg(final,str(output)+dataset['file_ending'],properties)
    return True
