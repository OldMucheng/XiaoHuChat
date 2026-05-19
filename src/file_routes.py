"""Image and file management routes."""

from __future__ import annotations

from fastapi import APIRouter


def create_file_router(image_manager) -> APIRouter:
    router = APIRouter()

    @router.get("/images/stats")
    def image_stats():
        return image_manager.stats()

    @router.post("/images/cleanup")
    def image_cleanup(max_age_hours: int = 0, max_count: int = 0):
        age = max_age_hours if max_age_hours > 0 else None
        count = max_count if max_count > 0 else None
        result = image_manager.cleanup(max_age_hours=age, max_count=count)
        result["stats_after"] = image_manager.stats()
        result["files_stats_after"] = image_manager.files_stats()
        return result

    @router.get("/files/stats")
    def files_stats():
        return image_manager.files_stats()

    return router
