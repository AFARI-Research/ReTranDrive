"""Mirrors a training run directory to S3 at every epoch boundary.

A pod-local run directory dies with the pod, and a Stage 2 run is 40 epochs of roughly 0.6 GB
each: losing it at epoch 39 costs the whole run. This walks the run directory after each epoch
and uploads whatever is new or has changed, so the copy in S3 is never more than one epoch
boundary behind what is on disk.

Enabled by NAVSIM_S3_OUTPUT_URI; see the registration in navsim/planning/script/run_training_full.py.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse

import pytorch_lightning as pl

logger = logging.getLogger(__name__)

# Sits in the run directory so a resume into the same directory does not re-upload the 24 GB it
# already sent. Excluded from the upload set: it changes on every sync and nothing reads it from S3.
MANIFEST_NAME = ".s3_sync_manifest.json"


def parse_s3_uri(uri: str) -> Tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"expected s3://bucket/optional/prefix, got {uri!r}")
    return parsed.netloc, parsed.path.strip("/")


class S3SyncCallback(pl.Callback):
    """Incrementally uploads ``source`` to ``destination`` once per epoch, from global rank 0."""

    def __init__(
        self,
        source: str,
        destination: str,
        endpoint_url: Optional[str] = None,
        region: Optional[str] = None,
    ) -> None:
        import boto3
        from boto3.s3.transfer import TransferConfig

        # Parsed here rather than at the first sync: a malformed URI should fail at startup, not
        # ninety minutes in. boto3.client() opens no connection, so it is free to build eagerly.
        self._bucket, self._prefix = parse_s3_uri(destination)
        self._source = Path(source).expanduser().resolve()
        self._manifest_path = self._source / MANIFEST_NAME

        client_kwargs = {}
        if endpoint_url:
            client_kwargs["endpoint_url"] = endpoint_url
        if region:
            client_kwargs["region_name"] = region
        self._s3 = boto3.client("s3", **client_kwargs)
        self._transfer_config = TransferConfig(
            multipart_threshold=64 * 1024 * 1024,
            multipart_chunksize=64 * 1024 * 1024,
            max_concurrency=8,
            use_threads=True,
        )
        # key -> (size, mtime_ns) as of the last successful upload of that key.
        self._uploaded: Dict[str, Tuple[int, int]] = {}
        self._thread: Optional[threading.Thread] = None

    # A checkpoint written at the end of epoch N is not on disk during on_train_epoch_end:
    # CallbackConnector._reorder_callbacks moves every Checkpoint callback to the end of the list,
    # so ModelCheckpoint saves after this class would have run. on_train_epoch_start for epoch N+1
    # is the first hook that sees it, and the gap between the two is seconds rather than an epoch.
    #
    # Off the training thread, because save_top_k=-1 means every epoch adds a new ~570 MB
    # checkpoint and rewrites last.ckpt: at the ~7 MB/s this store sustains, a synchronous upload
    # stalled the loop for six minutes per epoch, four hours over a 40-epoch run.
    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.current_epoch > 0:
            self._sync_async(trainer, f"epoch {trainer.current_epoch - 1} complete")

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        # Blocking on purpose: the process exits after this hook, so a backgrounded final sync
        # would be killed mid-upload and the last epoch would never reach the store.
        self._join()
        self._sync(trainer, "training complete")

    def _sync_async(self, trainer: pl.Trainer, reason: str) -> None:
        if not trainer.is_global_zero:
            return
        if self._thread is not None and self._thread.is_alive():
            # Skipping is safe rather than merely tolerable: the manifest records signatures, not
            # progress, so whatever this sync misses is re-offered by the next one.
            logger.warning("S3 sync still in flight, skipping (%s)", reason)
            return
        self._thread = threading.Thread(
            target=self._sync, args=(trainer, reason), name="s3-sync", daemon=True
        )
        self._thread.start()

    def _join(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._thread.join()

    def _sync(self, trainer: pl.Trainer, reason: str) -> None:
        if not trainer.is_global_zero:
            return
        try:
            self._load_manifest()
            uploaded_files, uploaded_bytes = self._upload_changed()
        except Exception as exc:
            # A 10-hour run must not die because the object store blinked. Only successfully
            # uploaded keys enter the manifest, so the next epoch retries exactly what is missing.
            logger.warning("S3 sync failed (%s), continuing: %s: %s", reason, type(exc).__name__, exc)
            return
        logger.info(
            "S3 sync (%s): %d file(s), %.1f MB -> s3://%s/%s",
            reason,
            uploaded_files,
            uploaded_bytes / 1e6,
            self._bucket,
            self._prefix,
        )

    def _load_manifest(self) -> None:
        if self._uploaded or not self._manifest_path.is_file():
            return
        with self._manifest_path.open() as handle:
            self._uploaded = {key: tuple(value) for key, value in json.load(handle).items()}

    def _upload_changed(self) -> Tuple[int, int]:
        uploaded_files = 0
        uploaded_bytes = 0
        for path in sorted(self._source.rglob("*")):
            if not path.is_file() or path.is_symlink() or path.name == MANIFEST_NAME:
                continue
            relative = path.relative_to(self._source).as_posix()
            key = f"{self._prefix}/{relative}" if self._prefix else relative
            stat = path.stat()
            # last.ckpt is rewritten every epoch at an almost identical size, so size alone would
            # never re-upload it. mtime recorded locally rather than read back from the object
            # store's LastModified, which would make correctness depend on the pod and the store
            # agreeing on the clock.
            signature = (stat.st_size, stat.st_mtime_ns)
            if self._uploaded.get(key) == signature:
                continue
            self._s3.upload_file(
                Filename=str(path), Bucket=self._bucket, Key=key, Config=self._transfer_config
            )
            self._uploaded[key] = signature
            uploaded_files += 1
            uploaded_bytes += stat.st_size

        if uploaded_files:
            with self._manifest_path.open("w") as handle:
                json.dump(self._uploaded, handle)
        return uploaded_files, uploaded_bytes
