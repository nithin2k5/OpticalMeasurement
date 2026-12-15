"""Background worker: inspect, store images, record in the database.

The GUI submits jobs and polls ``results`` from its own thread, so image
processing never blocks the interface. Only one job runs at a time; while
busy, further live-video triggers are dropped rather than queued (the next
cycle produces a fresh image anyway).
"""
from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from camera.image_capture import save_inspection_images
from core.measurement_engine import InspectionResult, MeasurementEngine
from database.db_manager import DatabaseManager
from database.models import InspectionRecord

log = logging.getLogger(__name__)


@dataclass
class Job:
    image: np.ndarray
    source: str
    save: bool = True


@dataclass
class JobResult:
    result: InspectionResult | None
    error: str | None = None


class InspectionService:
    def __init__(self, engine: MeasurementEngine, db: DatabaseManager, images_dir: Path, save_images: bool = True):
        self.engine = engine
        self.db = db
        self.images_dir = Path(images_dir)
        self.save_images = save_images
        self.results: "queue.Queue[JobResult]" = queue.Queue()
        self._jobs: "queue.Queue[Job | None]" = queue.Queue(maxsize=1)
        self._busy = threading.Event()
        self._thread = threading.Thread(target=self._run, name="inspection", daemon=True)
        self._thread.start()

    @property
    def busy(self) -> bool:
        return self._busy.is_set() or not self._jobs.empty()

    def set_engine(self, engine: MeasurementEngine) -> None:
        self.engine = engine  # picked up by the next job

    def submit(self, image: np.ndarray, source: str, save: bool = True) -> bool:
        if self.busy:
            return False
        try:
            self._jobs.put_nowait(Job(image, source, save))
            return True
        except queue.Full:
            return False

    def shutdown(self) -> None:
        try:
            self._jobs.put(None, timeout=1)
        except queue.Full:
            pass
        self._thread.join(timeout=5)

    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            self._busy.set()
            try:
                self.results.put(JobResult(self.process(job)))
            except Exception as e:
                log.exception("Inspection job failed")
                self.results.put(JobResult(None, f"{type(e).__name__}: {e}"))
            finally:
                self._busy.clear()

    def process(self, job: Job) -> InspectionResult:
        result = self.engine.inspect(job.image, job.source)
        if not job.save:
            return result
        orig = ann = None
        if self.save_images:
            try:
                orig, ann = save_inspection_images(self.images_dir, job.image, result)
            except OSError as e:
                result.warnings.append(f"Images could not be saved: {e}")
        result.image_path, result.annotated_path = orig, ann
        result.record_id = self.db.insert(InspectionRecord.from_result(result, orig, ann))
        return result

    def store_correction(self, result: InspectionResult) -> None:
        """Persist an operator-accepted manual correction over the original record."""
        ann = result.annotated_path
        if self.save_images and result.image is not None:
            from core.annotator import annotate
            from core.image_processor import save_image
            if ann is None:
                from camera.image_capture import inspection_image_paths
                _, ann_p = inspection_image_paths(self.images_dir, result.timestamp, "manual")
                ann = str(ann_p)
            save_image(ann, annotate(result))
            result.annotated_path = ann
        rec = InspectionRecord.from_result(result, result.image_path, ann)
        if result.record_id is None:
            result.record_id = self.db.insert(rec)
        else:
            self.db.update(result.record_id, rec)
