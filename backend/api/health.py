"""Health and live hardware telemetry router."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import psutil
import torch
from fastapi import APIRouter

from backend.services.job_manager import job_manager

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def get_health() -> Dict[str, Any]:
    cuda_ok = torch.cuda.is_available()
    vram_total_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1) if cuda_ok else 0.0
    vram_alloc_mb = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 1) if cuda_ok else 0.0
    vm = psutil.virtual_memory()
    return {
        "status": "ok",
        "timestamp": datetime.now().isoformat(),
        "hardware": {
            "cuda_available": cuda_ok,
            "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else "CPU",
            "vram_total_mb": vram_total_mb,
            "vram_allocated_mb": vram_alloc_mb,
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_used_gb": round(vm.used / (1024 ** 3), 2),
            "ram_total_gb": round(vm.total / (1024 ** 3), 2),
        },
        "active_jobs": job_manager.active_jobs_count(),
        "total_jobs": len(job_manager.list_jobs()),
        "auto_training_disabled": True,
    }
