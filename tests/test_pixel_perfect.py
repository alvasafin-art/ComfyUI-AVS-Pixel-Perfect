import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch


def load_pack():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("avs_pixel_perfect_under_test", root / "__init__.py")
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    real_folder_paths = sys.modules.get("folder_paths")
    sys.modules["folder_paths"] = SimpleNamespace()
    try:
        spec.loader.exec_module(package)
    finally:
        if real_folder_paths is None:
            del sys.modules["folder_paths"]
        else:
            sys.modules["folder_paths"] = real_folder_paths
    return sys.modules[f"{spec.name}.nodes"], sys.modules[f"{spec.name}.pixel_perfect"]


nodes, pixel_perfect = load_pack()


class PixelPerfectTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(nodes.folder_paths, "get_temp_directory", lambda: directory, create=True))
        self.workflow = {"workflow": {"id": "workflow-a"}}
        self.prepare = nodes.AVSPixelPerfectPrepare()
        self.restore = nodes.AVSPixelPerfectRestore()
        self.original = torch.full((1, 93, 125, 3), 0.25)

    def test_continuation_edits_the_previous_result_and_keeps_other_pixels(self):
        padded, frame, width, height = self.prepare.prepare(self.original, unique_id="12")
        self.assertEqual((width, height), (128, 96))
        first = padded.clone()
        first[:, 18:35, 18:35, :] = torch.tensor([1.0, 0.0, 0.0])
        added, = self.restore.restore(first, frame, extra_pnginfo=self.workflow)
        self.assertGreater(float(added[0, 24, 24, 0]), 0.9)

        prepare_args = {"unique_id": "12", "extra_pnginfo": self.workflow}
        continued, frame, _, _ = self.prepare.prepare(self.original, True, **prepare_args)
        self.assertTrue(torch.equal(frame.source, self.original))
        self.assertTrue(torch.equal(continued[:, 1:94, 1:126], added))
        second = continued.clone()
        second[:, 60:75, 75:92, :] = torch.tensor([0.0, 1.0, 0.0])
        another, = self.restore.restore(second, frame, extra_pnginfo=self.workflow)
        self.assertTrue(torch.equal(another[:, 17:34, 17:34], added[:, 17:34, 17:34]))
        self.assertGreater(float(another[0, 67, 83, 1]), 0.9)

        continued, frame, _, _ = self.prepare.prepare(self.original, True, **prepare_args)
        third = continued.clone()
        third[:, 18:35, 18:35, :] = torch.tensor([0.0, 0.0, 1.0])
        edited, = self.restore.restore(third, frame, extra_pnginfo=self.workflow)
        self.assertGreater(float(edited[0, 24, 24, 2]), 0.9)
        self.assertTrue(torch.equal(edited[:, 61:72, 76:89], another[:, 61:72, 76:89]))
        self.assertTrue(torch.equal(edited[:, :10], self.original[:, :10]))

        reset, frame, _, _ = self.prepare.prepare(self.original, **prepare_args)
        self.assertIsNone(frame.previous)
        self.assertTrue(torch.equal(reset, padded))

    def test_history_is_scoped_to_source_workflow_and_prepare_node(self):
        padded, frame, _, _ = self.prepare.prepare(self.original, unique_id="12")
        self.restore.restore(padded, frame, extra_pnginfo=self.workflow)
        cases = (
            (self.original + 0.01, "12", self.workflow),
            (self.original, "13", self.workflow),
            (self.original, "12", {"workflow": {"id": "workflow-b"}}),
        )
        for source, node_id, workflow in cases:
            with self.subTest(node_id=node_id, workflow=workflow):
                _, frame, _, _ = self.prepare.prepare(source, True, node_id, workflow)
                self.assertIsNone(frame.previous)

    def test_blend_radius_zero_default_and_wider(self):
        source = np.full((96, 128, 3), 64, dtype=np.uint8)
        edit = source + 7
        edit[23:42, 29:65] = [192, 128, 0]
        default, default_copied = pixel_perfect.restore_rgb8(source, edit)
        explicit, explicit_copied = pixel_perfect.restore_rgb8(source, edit, 5)
        hard, hard_copied = pixel_perfect.restore_rgb8(source, edit, 0)
        wide, wide_copied = pixel_perfect.restore_rgb8(source, edit, 16)
        np.testing.assert_array_equal(default, explicit)
        np.testing.assert_array_equal(default_copied, explicit_copied)
        self.assertGreater(hard_copied.sum(), default_copied.sum())
        self.assertGreater(default_copied.sum(), wide_copied.sum())
        np.testing.assert_array_equal(hard[~hard_copied], edit[~hard_copied])
        np.testing.assert_array_equal(hard[hard_copied], source[hard_copied])


if __name__ == "__main__":
    unittest.main()
