"""Independent PEMS loop-sensor forecasting router (strictly separated from video forecasting)."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Query

from backend.services.forecaster_pems import (
    PEMSCheckpointError,
    PEMSInputError,
    PEMSTrafficForecaster,
)

router = APIRouter(prefix="/api/pems", tags=["pems"])
_pems_forecaster = PEMSTrafficForecaster()


@router.get("/datasets")
def list_pems_datasets() -> Dict[str, Any]:
    return _pems_forecaster.list_datasets()


@router.get("/forecast/{dataset}")
def run_pems_forecast(
    dataset: str,
    sensor_id: int = Query(default=0, ge=0),
    start_idx: int = Query(default=0, ge=0),
    num_steps: int = Query(default=144, ge=12, le=288),
) -> Dict[str, Any]:
    try:
        slice_res = _pems_forecaster.evaluate_chronological_slice(
            dataset=dataset,
            sensor_id=sensor_id,
            start_idx=start_idx,
            num_steps=num_steps,
        )
        window_res = _pems_forecaster.forecast_sensor_window(
            dataset=dataset,
            sensor_id=sensor_id,
            start_idx=start_idx,
        )
        return {
            "source_type": "independent_pems_loop_sensor",
            "isolated_from_video_forecasting": True,
            "slice_evaluation": slice_res,
            "sample_window": window_res,
        }
    except PEMSInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PEMSCheckpointError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
