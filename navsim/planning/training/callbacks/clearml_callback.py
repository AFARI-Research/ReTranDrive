"""Pushes epoch / iteration / throughput to the ClearML task a run belongs to.

A training job launched through ClearML carries ``CLEARML_TASK_ID`` into the process. Nothing in
the training loop read it, so the task page showed a run with nothing on it: Lightning logs into a
TensorBoard file inside ``output_dir``, which until now only the S3 sync ever looked at.

Three series, not the loss curves. Attaching to TensorBoard is what would give the curves for free,
but the SDK does that by patching every ``self.log()`` in the process, which is a decision about how
this run reports itself rather than a decision about progress; the three numbers that answer "is
this run alive, and how fast" are cheaper to send directly and cannot change anything else.

Off unless ``CLEARML_TASK_ID`` is set, and off if the clearml SDK is not importable. Same spirit as
NAVSIM_S3_OUTPUT_URI: no default, because a local run or an eval pod has no business writing
into someone's project. Both cases log the reason once, at the start of training -- a run that
reports nothing into ClearML should not be silent about why.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

import pytorch_lightning as pl

logger = logging.getLogger(__name__)

TASK_ID_ENV = "CLEARML_TASK_ID"


class ClearMLProgressCallback(pl.Callback):
    """Reports ``epoch``, ``iter`` and ``speed`` (iterations/second) from global rank 0."""

    def __init__(self, log_every_n_steps: int = 50) -> None:
        """
        :param log_every_n_steps: training batches between reports. A Stage 2 run is 23k steps, so
            one report per step is 23k points on a plot that only needs a few hundred to show its
            shape, and one report per epoch says nothing at all about a step that is slowing down.
        """
        super().__init__()
        self.log_every_n_steps = log_every_n_steps
        self._task = None
        self._logger = None
        # Counted here rather than read off trainer.global_step, which advances once per optimizer
        # step: with accumulate_grad_batches > 1 two reports would land on the same iteration and the
        # second would overwrite the first.
        self._batches_done = 0
        self._last_report_batches: Optional[int] = None
        self._last_report_time: Optional[float] = None

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        # Connected here rather than in __init__: under DDP the callback is built in the parent and
        # unpickled into each rank, so anything opened in the constructor would be a stale handle
        # from a process that is not the one reporting.
        if self._logger is not None or not trainer.is_global_zero:
            return

        task_id = os.environ.get(TASK_ID_ENV, "").strip()
        if not task_id:
            logger.info("ClearML progress reporting off: %s is unset.", TASK_ID_ENV)
            return

        try:
            from clearml import Task

            # get_task, not init: the agent has already created and started this task, and Task.init
            # would additionally patch TensorBoard and pytorch model IO for the rest of the process --
            # a side effect this callback has no business having. An unknown task id, a missing
            # clearml.conf and an SDK that is not installed all land in the same except.
            self._task = Task.get_task(task_id=task_id)
            self._logger = self._task.get_logger()
        except Exception as exc:
            logger.warning(
                "ClearML progress reporting off: could not attach to task %s: %s: %s",
                task_id,
                type(exc).__name__,
                exc,
            )
            self._task = None
            self._logger = None
            return

        logger.info("ClearML progress reporting on: task %s, every %d steps", task_id, self.log_every_n_steps)

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs,
        batch,
        batch_idx: int,
    ) -> None:
        if self._logger is None or not trainer.is_global_zero:
            return

        self._batches_done += 1
        if self._batches_done % self.log_every_n_steps:
            return

        now = time.monotonic()
        iteration = self._batches_done

        # Rate over the interval since the last report, not over the run so far: a step that is
        # getting slower is the thing this series exists to show, and a run-long average cannot show
        # it. The first interval carries the warmup -- cudnn autotuning, the first allreduce -- and
        # reads low; it is one point on the plot, and the alternative is a knob.
        values = [("epoch", float(trainer.current_epoch)), ("iter", float(iteration))]
        if self._last_report_time is not None and now > self._last_report_time:
            values.append(("speed", (iteration - self._last_report_batches) / (now - self._last_report_time)))

        try:
            for name, value in values:
                # Against iteration, so all three share the x-axis the loss curves will use, and as
                # a single value too: that is what the task page shows without opening a plot.
                self._logger.report_scalar(title=name, series=name, value=value, iteration=iteration)
                self._logger.report_single_value(name=name, value=value)
        except Exception as exc:
            # A 40-epoch run must not die because the ClearML server blinked. Once is enough -- a
            # server that refused one report is not going to take the next 23k either.
            logger.warning(
                "ClearML progress reporting disabled after %s: %s", type(exc).__name__, exc
            )
            self._task = None
            self._logger = None
            return

        self._last_report_batches = iteration
        self._last_report_time = now

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if self._task is None or not trainer.is_global_zero:
            return
        try:
            # Reports go into a queue drained by a background thread, and the process exits as soon
            # as fit() returns -- so without this the last reports say nothing, and the last report
            # is the one that answers "where did this run get to".
            self._task.flush(wait_for_uploads=True)
        except Exception as exc:
            logger.warning("ClearML final flush failed: %s: %s", type(exc).__name__, exc)
