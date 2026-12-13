from fastapi import APIRouter

from agent import controller

router = APIRouter()
router.add_api_route("/health", controller.health, methods=["GET"])
router.add_api_route("/memory/{name}", controller.save, methods=["PUT"])
router.add_api_route("/memory/{name}", controller.forget, methods=["DELETE"])
router.add_api_route("/confirm/{proposal}", controller.confirm, methods=["POST"])
router.add_api_route("/chat", controller.chat, methods=["POST"])
