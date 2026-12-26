from __future__ import annotations

import logging
import unittest

from teia.core.runtime.engine import _LightningSetupFilter, _suppress_lightning_setup_logs


class LightningLoggingTests(unittest.TestCase):
    def test_setup_filter_blocks_setup_lines_only(self) -> None:
        filter_ = _LightningSetupFilter()

        litlogger_record = logging.LogRecord(
            name="lightning.pytorch.utilities.rank_zero",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="💡 Tip: For seamless cloud logging and experiment tracking, try installing litlogger.",
            args=(),
            exc_info=None,
        )
        gpu_record = logging.LogRecord(
            name="lightning.pytorch.utilities.rank_zero",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="GPU available: True (cuda), used: True",
            args=(),
            exc_info=None,
        )
        stop_record = logging.LogRecord(
            name="lightning.pytorch.utilities.rank_zero",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="`Trainer.fit` stopped: `max_epochs=30` reached.",
            args=(),
            exc_info=None,
        )

        self.assertFalse(filter_.filter(litlogger_record))
        self.assertFalse(filter_.filter(gpu_record))
        self.assertTrue(filter_.filter(stop_record))

    def test_setup_filter_registration_is_idempotent(self) -> None:
        logger = logging.getLogger("lightning.pytorch.utilities.rank_zero")
        before = sum(isinstance(filter_, _LightningSetupFilter) for filter_ in logger.filters)

        _suppress_lightning_setup_logs()
        _suppress_lightning_setup_logs()

        after = sum(isinstance(filter_, _LightningSetupFilter) for filter_ in logger.filters)
        self.assertEqual(after, max(before, 1))


if __name__ == "__main__":
    unittest.main()
