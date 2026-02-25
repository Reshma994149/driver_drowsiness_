from config import db
from datetime import datetime

collection = db["alerts"]

def save_alert(status):
    collection.insert_one({
        "status": status,
        "timestamp": datetime.utcnow()
    })

def get_alerts():
    return list(collection.find({}, {"_id": 0}))