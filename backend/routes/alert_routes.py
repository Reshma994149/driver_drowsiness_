from flask import Blueprint, Response
from services.drowsiness_service import generate_frames

alert_bp = Blueprint('alert', __name__)

@alert_bp.route('/video')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')