import json
import os
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path

import numpy as np
from bson import ObjectId
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, session
from PIL import Image
from tensorflow.keras.models import load_model
from werkzeug.security import check_password_hash, generate_password_hash

try:
    from pymongo import ASCENDING, DESCENDING, MongoClient
except ImportError:
    MongoClient = None
    ASCENDING = 1
    DESCENDING = -1

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR.parent / "model"
MODEL_PATH = MODEL_DIR / "skin_disease_model.h5"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
IMG_SIZE = (224, 224)
ENV_PATH = BASE_DIR.parent / ".env"

DEFAULT_CLASS_NAMES = ["Acne", "Eczema", "Psoriasis", "Melanoma", "Normal"]
VALID_ROLES = {"patient", "doctor", "admin"}

DISEASE_INFO = {
    "Acne": "Acne is a common skin condition caused by clogged hair follicles and inflammation.",
    "Eczema": "Eczema causes itchy, inflamed patches of skin and may flare in dry or allergic conditions.",
    "Psoriasis": "Psoriasis is an immune-related condition that causes rapid skin cell buildup and scaling.",
    "Melanoma": "Melanoma is a serious skin cancer. Immediate dermatologist evaluation is strongly recommended.",
    "Normal": "Skin appears normal with no obvious disease pattern detected in this image.",
}

ROOT_CAUSES = {
    "Acne": [
        "Excess oil production and clogged pores",
        "Hormonal changes",
        "Bacterial growth and local inflammation",
    ],
    "Eczema": [
        "Skin barrier dysfunction",
        "Allergic or irritant triggers",
        "Dry skin and immune overreaction",
    ],
    "Psoriasis": [
        "Immune system overactivity",
        "Genetic predisposition",
        "Stress, infections, or medication triggers",
    ],
    "Melanoma": [
        "UV exposure from sunlight or tanning",
        "Genetic susceptibility",
        "Multiple atypical moles or prior skin damage",
    ],
    "Normal": [
        "No major disease pattern detected",
        "Routine skincare and observation are still important",
    ],
}

TREATMENT_SUGGESTIONS = {
    "Acne": [
        "Use gentle cleanser and non-comedogenic moisturizer",
        "Consider benzoyl peroxide or salicylic acid",
        "Consult dermatologist for severe/cystic acne",
    ],
    "Eczema": [
        "Use fragrance-free moisturizers regularly",
        "Avoid known irritants and hot showers",
        "Consider topical anti-inflammatory treatment after medical advice",
    ],
    "Psoriasis": [
        "Use emollients and medicated topical treatments",
        "Reduce stress and skin irritation triggers",
        "Seek dermatologist guidance for long-term therapy",
    ],
    "Melanoma": [
        "Urgent dermatologist or oncologist consultation",
        "Do not delay biopsy/clinical confirmation",
        "Follow specialist-directed treatment plan",
    ],
    "Normal": [
        "Maintain regular cleansing and sun protection",
        "Monitor for any new or changing lesion",
        "Schedule check-up if symptoms persist",
    ],
}

DOCTOR_MESSAGE = {
    "Acne": "Consider a dermatologist if acne is painful, cystic, or persistent.",
    "Eczema": "Moisturize regularly and consult a dermatologist for severe itching or recurring flare-ups.",
    "Psoriasis": "Consult a dermatologist for treatment planning and long-term management.",
    "Melanoma": "Please seek urgent in-person evaluation by a dermatologist or oncologist.",
    "Normal": "If symptoms continue despite this result, consult a dermatologist for confirmation.",
}

app = Flask(__name__)
load_dotenv(ENV_PATH)
app.secret_key = os.getenv("SECRET_KEY", "dev-secret-change-this")

model = None
class_names = DEFAULT_CLASS_NAMES
mongo_db = None
mongo_predictions = None
mongo_users = None
mongo_consultations = None
mongo_status_message = "MongoDB is not configured. Set MONGO_URI to enable history."


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_class_names() -> list[str]:
    if CLASS_NAMES_PATH.exists():
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
            classes = json.load(file)
        if isinstance(classes, list) and classes:
            return classes
    return DEFAULT_CLASS_NAMES


def init_model() -> None:
    global model, class_names
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run model/train_model.py first."
        )
    model = load_model(MODEL_PATH.as_posix())
    class_names = load_class_names()


def init_mongodb() -> None:
    global mongo_db, mongo_predictions, mongo_users, mongo_consultations, mongo_status_message
    load_dotenv(ENV_PATH)

    mongo_uri = os.getenv("MONGO_URI")
    if not mongo_uri or MongoClient is None:
        if MongoClient is None:
            mongo_status_message = "pymongo package is missing. Install dependencies first."
        return

    try:
        client = MongoClient(mongo_uri, serverSelectionTimeoutMS=3000)
        client.admin.command("ping")
        mongo_db = client[os.getenv("MONGO_DB_NAME", "skin_disease_ai")]
        pred_collection = os.getenv("MONGO_PRED_COLLECTION") or os.getenv(
            "MONGO_COLLECTION_NAME", "predictions"
        )
        mongo_predictions = mongo_db[pred_collection]
        mongo_users = mongo_db[os.getenv("MONGO_USER_COLLECTION", "users")]
        mongo_consultations = mongo_db[os.getenv("MONGO_CONSULT_COLLECTION", "consultations")]

        mongo_users.create_index([("email", ASCENDING)], unique=True)
        mongo_predictions.create_index([("user_id", ASCENDING), ("timestamp", DESCENDING)])
        mongo_consultations.create_index([("patient_user_id", ASCENDING), ("timestamp", DESCENDING)])
        mongo_consultations.create_index([("status", ASCENDING), ("timestamp", DESCENDING)])
        mongo_status_message = "MongoDB connected."
    except Exception as exc:
        mongo_db = None
        mongo_predictions = None
        mongo_users = None
        mongo_consultations = None
        mongo_status_message = f"MongoDB connection failed: {exc}"


def preprocess_image(image_file) -> np.ndarray:
    image = Image.open(image_file).convert("RGB")
    image = image.resize(IMG_SIZE)
    image_array = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(image_array, axis=0)


def serialize_document(document: dict | None) -> dict | None:
    if not document:
        return None
    output = dict(document)
    if "_id" in output:
        output["id"] = str(output.pop("_id"))
    return output


def mongo_ready_or_error():
    if mongo_db is None:
        return jsonify({"error": mongo_status_message}), 503
    return None


def get_current_user():
    if mongo_users is None:
        return None
    user_id = session.get("user_id")
    if not user_id:
        return None
    try:
        return mongo_users.find_one({"_id": ObjectId(user_id)})
    except Exception:
        return None


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        user = get_current_user()
        if not user:
            return jsonify({"error": "Login required."}), 401
        return fn(user, *args, **kwargs)

    return wrapper


def roles_required(*allowed_roles):
    allowed = set(allowed_roles)

    def decorator(fn):
        @wraps(fn)
        def wrapper(user, *args, **kwargs):
            if user.get("role") not in allowed:
                return jsonify({"error": "Access denied for your role."}), 403
            return fn(user, *args, **kwargs)

        return wrapper

    return decorator


def prediction_analysis(predictions: np.ndarray) -> list[dict]:
    top_k = min(3, len(class_names))
    indices = np.argsort(predictions)[::-1][:top_k]
    return [
        {"disease": class_names[i], "confidence": round(float(predictions[i]) * 100, 2)}
        for i in indices
    ]


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/api/me", methods=["GET"])
def me():
    user = get_current_user()
    if not user:
        return jsonify({"logged_in": False})
    return jsonify(
        {
            "logged_in": True,
            "user": {
                "id": str(user["_id"]),
                "name": user["name"],
                "email": user["email"],
                "role": user["role"],
            },
            "mongo_status": mongo_status_message,
        }
    )


@app.route("/api/register", methods=["POST"])
def register():
    mongo_error = mongo_ready_or_error()
    if mongo_error:
        return mongo_error

    payload = request.get_json(silent=True) or {}
    name = (payload.get("name") or "").strip()
    email = (payload.get("email") or "").strip().lower()
    password = payload.get("password") or ""
    role = (payload.get("role") or "").strip().lower()

    if not all([name, email, password, role]):
        return jsonify({"error": "name, email, password, and role are required."}), 400
    if role not in VALID_ROLES:
        return jsonify({"error": "Invalid role. Use patient, doctor, or admin."}), 400
    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters."}), 400

    if mongo_users.find_one({"email": email}):
        return jsonify({"error": "Email already registered."}), 409

    created = {
        "name": name,
        "email": email,
        "role": role,
        "password_hash": generate_password_hash(password),
        "created_at": now_iso(),
    }
    result = mongo_users.insert_one(created)
    session["user_id"] = str(result.inserted_id)

    return jsonify(
        {
            "message": "Registration successful.",
            "user": {"id": str(result.inserted_id), "name": name, "email": email, "role": role},
        }
    )


@app.route("/api/login", methods=["POST"])
def login():
    mongo_error = mongo_ready_or_error()
    if mongo_error:
        return mongo_error

    payload = request.get_json(silent=True) or {}
    email = (payload.get("email") or "").strip().lower()
    password = payload.get("password") or ""

    if not email or not password:
        return jsonify({"error": "email and password are required."}), 400

    user = mongo_users.find_one({"email": email})
    if not user or not check_password_hash(user["password_hash"], password):
        return jsonify({"error": "Invalid email or password."}), 401

    session["user_id"] = str(user["_id"])
    return jsonify(
        {
            "message": "Login successful.",
            "user": {
                "id": str(user["_id"]),
                "name": user["name"],
                "email": user["email"],
                "role": user["role"],
            },
        }
    )


@app.route("/api/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"message": "Logged out."})


@app.route("/predict", methods=["POST"])
@login_required
def predict(user):
    if "image" not in request.files:
        return jsonify({"error": "No image file uploaded. Use form-data key 'image'."}), 400

    image_file = request.files["image"]
    if image_file.filename.strip() == "":
        return jsonify({"error": "Uploaded image filename is empty."}), 400

    if model is None:
        return jsonify({"error": "Model is not loaded."}), 500

    image_batch = preprocess_image(image_file)
    probabilities = model.predict(image_batch, verbose=0)[0]
    best_index = int(np.argmax(probabilities))
    confidence = float(probabilities[best_index])
    disease = class_names[best_index]
    analysis = prediction_analysis(probabilities)

    result = {
        "disease": disease,
        "confidence": round(confidence * 100, 2),
        "analysis": analysis,
        "description": DISEASE_INFO.get(disease, "No description available."),
        "root_causes": ROOT_CAUSES.get(disease, []),
        "suggested_treatment": TREATMENT_SUGGESTIONS.get(disease, []),
        "doctor_recommendation": DOCTOR_MESSAGE.get(
            disease, "Consult a dermatologist for a detailed diagnosis."
        ),
        "consultation_available": True,
        "timestamp": now_iso(),
    }

    prediction_record = {
        "user_id": str(user["_id"]),
        "user_name": user["name"],
        "user_email": user["email"],
        "user_role": user["role"],
        "filename": image_file.filename,
        **result,
    }
    inserted_id = None
    if mongo_predictions is not None:
        insert_result = mongo_predictions.insert_one(prediction_record)
        inserted_id = str(insert_result.inserted_id)

    return jsonify({**result, "prediction_id": inserted_id})


@app.route("/history", methods=["GET"])
@login_required
def history(user):
    if mongo_predictions is None:
        return jsonify({"enabled": False, "message": mongo_status_message, "history": []})

    items = (
        mongo_predictions.find({"user_id": str(user["_id"])}, {"_id": 0})
        .sort("timestamp", -1)
        .limit(10)
    )
    return jsonify({"enabled": True, "history": list(items)})


@app.route("/api/consultation/request", methods=["POST"])
@login_required
@roles_required("patient")
def create_consultation_request(user):
    if mongo_consultations is None:
        return jsonify({"error": mongo_status_message}), 503

    payload = request.get_json(silent=True) or {}
    message = (payload.get("message") or "").strip()
    prediction_id = payload.get("prediction_id")

    if not message:
        return jsonify({"error": "message is required."}), 400

    request_doc = {
        "patient_user_id": str(user["_id"]),
        "patient_name": user["name"],
        "patient_email": user["email"],
        "message": message,
        "prediction_id": prediction_id,
        "status": "pending",
        "doctor_response": "",
        "doctor_id": None,
        "doctor_name": None,
        "timestamp": now_iso(),
        "responded_at": None,
    }
    created = mongo_consultations.insert_one(request_doc)
    return jsonify({"message": "Consultation request submitted.", "request_id": str(created.inserted_id)})


@app.route("/api/consultation/my", methods=["GET"])
@login_required
@roles_required("patient")
def my_consultations(user):
    if mongo_consultations is None:
        return jsonify({"error": mongo_status_message}), 503

    items = (
        mongo_consultations.find({"patient_user_id": str(user["_id"])})
        .sort("timestamp", -1)
        .limit(20)
    )
    return jsonify({"requests": [serialize_document(item) for item in items]})


@app.route("/api/consultation/queue", methods=["GET"])
@login_required
@roles_required("doctor", "admin")
def consultation_queue(_user):
    if mongo_consultations is None:
        return jsonify({"error": mongo_status_message}), 503

    status = (request.args.get("status") or "pending").strip().lower()
    query = {} if status == "all" else {"status": status}
    items = mongo_consultations.find(query).sort("timestamp", -1).limit(50)
    return jsonify({"requests": [serialize_document(item) for item in items]})


@app.route("/api/consultation/respond/<request_id>", methods=["POST"])
@login_required
@roles_required("doctor", "admin")
def consultation_respond(user, request_id):
    if mongo_consultations is None:
        return jsonify({"error": mongo_status_message}), 503

    payload = request.get_json(silent=True) or {}
    response_message = (payload.get("response") or "").strip()
    if not response_message:
        return jsonify({"error": "response is required."}), 400

    try:
        oid = ObjectId(request_id)
    except Exception:
        return jsonify({"error": "Invalid request id."}), 400

    update = {
        "$set": {
            "doctor_response": response_message,
            "doctor_id": str(user["_id"]),
            "doctor_name": user["name"],
            "status": "responded",
            "responded_at": now_iso(),
        }
    }
    result = mongo_consultations.update_one({"_id": oid}, update)
    if result.matched_count == 0:
        return jsonify({"error": "Consultation request not found."}), 404
    return jsonify({"message": "Response submitted."})


@app.route("/api/admin/users", methods=["GET"])
@login_required
@roles_required("admin")
def admin_users(_user):
    if mongo_users is None:
        return jsonify({"error": mongo_status_message}), 503

    users = mongo_users.find({}, {"password_hash": 0}).sort("created_at", -1).limit(200)
    return jsonify({"users": [serialize_document(item) for item in users]})


if __name__ == "__main__":
    init_model()
    init_mongodb()
    app.run(host="0.0.0.0", port=5000, debug=True)
