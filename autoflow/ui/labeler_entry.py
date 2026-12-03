"""AutoFlow's Labeler entry point: persist an atomic sidecar on each Save."""
import argparse
import os
from pathlib import Path
import tempfile
import numpy as np


def save_sidecar(mask, destination):
    import nrrd
    destination = Path(destination)
    original = np.asarray(mask.transform.to_original(mask.data), dtype=np.int16)
    affine = np.asarray(mask.nifti_affine, float)
    header = {'space': 'right-anterior-superior', 'space directions':
              np.vstack((affine[:3, :3].T, [np.nan]*3)) if original.ndim == 4 else affine[:3, :3].T,
              'space origin': affine[:3, 3], 'kinds': ['domain']*3 + (['list'] if original.ndim == 4 else []),
              'space units': ['mm'] * 3, 'encoding': 'gzip'}
    labels = mask.header.get('SpatioTemporalLabelerLabels')
    if labels:
        header['SpatioTemporalLabelerLabels'] = labels
    # Same directory keeps the final replace atomic, including network shares.
    with tempfile.TemporaryDirectory(prefix='.autoflow_seg_', dir=destination.parent) as directory:
        temporary = Path(directory)/destination.name
        nrrd.write(str(temporary), original, header=header, index_order='F')
        os.replace(temporary, destination)


class ActiveHistoryMixin:
    """Keep the AutoFlow-launched Labeler on its active mask or image when undoing."""

    def _active_history_index(self, stack):
        image, active_mask = self.active_image, self.active_mask
        for index in range(len(stack) - 1, -1, -1):
            command = stack[index]
            mask = getattr(command, "mask", None)
            if mask is not None:
                if mask is active_mask and image is not None and image.compatible_with(mask):
                    return index
            elif image is not None and getattr(command, "image", None) is image:
                return index
        return None

    def undo(self):
        index = self._active_history_index(self._undo_stack)
        if index is not None:
            self._undo_stack.append(self._undo_stack.pop(index))
            super().undo()

    def redo(self):
        index = self._active_history_index(self._redo_stack)
        if index is not None:
            self._redo_stack.append(self._redo_stack.pop(index))
            super().redo()

    def _update_enabled_state(self):
        super()._update_enabled_state()
        self.undo_action.setEnabled(self._active_history_index(self._undo_stack) is not None)
        self.redo_action.setEnabled(self._active_history_index(self._redo_stack) is not None)


def main():
    from spatiotemporal_labeler import app as labeler
    from spatiotemporal_labeler.ui import MainWindow
    from PySide6.QtWidgets import QMessageBox
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--save-sidecar', type=Path)
    options, rest = parser.parse_known_args()
    original = MainWindow._save_specific_mask
    startup = labeler.build_parser().parse_args(rest)
    seed = startup.mask[0].resolve() if startup.mask else None
    tracked_masks = set()

    def save(self, mask, save_as=False):
        if mask.path is not None and seed is not None and Path(mask.path).resolve() == seed:
            tracked_masks.add(id(mask))
        saved = original(self, mask, save_as)
        if saved and id(mask) in tracked_masks and options.save_sidecar is not None:
            try:
                save_sidecar(mask, options.save_sidecar)
            except Exception as exc:
                mask.dirty = True
                QMessageBox.critical(self, 'Segmentation sidecar could not be saved',
                                     f'{options.save_sidecar}\n{exc}\nRetry Save after fixing the destination.')
                return False
        return saved
    class AutoFlowLabelerWindow(ActiveHistoryMixin, MainWindow):
        _save_specific_mask = save

    labeler.MainWindow = AutoFlowLabelerWindow
    return labeler.main(rest)


if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()
    raise SystemExit(main())
