import json
import os
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from uuid import uuid4

import numpy as np
from bson import ObjectId
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, session
from PIL import Image
from tensorflow.keras.models import load_model
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

try:
    from pymongo import ASCENDING, DESCENDING, MongoClient
except ImportError:
    MongoClient = None
    ASCENDING = 1
    DESCENDING = -1

try:
    import certifi
except ImportError:
    certifi = None

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR.parent / "model"
MODEL_PATH = MODEL_DIR / "skin_disease_model.h5"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
IMG_SIZE = (224, 224)
ENV_PATH = BASE_DIR.parent / ".env"
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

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


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def build_mongo_client_options(mongo_uri: str) -> dict:
    options = {
        "serverSelectionTimeoutMS": env_int("MONGO_SERVER_SELECTION_TIMEOUT_MS", 10000),
        "connectTimeoutMS": env_int("MONGO_CONNECT_TIMEOUT_MS", 20000),
        "socketTimeoutMS": env_int("MONGO_SOCKET_TIMEOUT_MS", 20000),
    }

    tls_enabled = mongo_uri.startswith("mongodb+srv://") or env_flag("MONGO_TLS", False)
    if tls_enabled:
        options["tls"] = True
        ca_file = (os.getenv("MONGO_TLS_CA_FILE") or "").strip()
        if ca_file:
            options["tlsCAFile"] = ca_file
        elif certifi is not None:
            options["tlsCAFile"] = certifi.where()

    if env_flag("MONGO_TLS_ALLOW_INVALID_CERTS", False):
        options["tlsAllowInvalidCertificates"] = True

    return options


def simplify_mongo_error(error: Exception) -> str:
    message = str(error).lower()
    if "ssl handshake failed" in message or "tlsv1_alert_internal_error" in message:
        return (
            "MongoDB TLS handshake failed. Check Atlas IP allow list and TLS cert chain "
            "(set MONGO_TLS_CA_FILE or install certifi)."
        )
    if "authentication failed" in message:
        return "MongoDB authentication failed. Verify username/password in MONGO_URI."
    if "replicasetnoprimary" in message or "server selection timeout" in message:
        return "MongoDB primary not reachable. Check Atlas cluster status, URI, and network."
    return "MongoDB connection failed. Verify MONGO_URI and network access."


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
        client = MongoClient(mongo_uri, **build_mongo_client_options(mongo_uri))
        client.admin.command("ping")
        mongo_db = client[os.getenv("MONGO_DB_NAME", "skin_disease_ai")]
        pred_collection = os.getenv("MONGO_PRED_COLLECTION") or os.getenv(
            "MONGO_COLLECTION_NAME", "predictions"
        )
        mongo_predictions = mongo_db[pred_collection]
        mongo_users = mongo_db[os.getenv("MONGO_USER_COLLECTION", "users")]
        mongo_consultations = mongo_db[os.getenv("MONGO_CONSULT_COLLECTION", "consultations")]

        mongo_users.create_index([("email", ASCENDING)], unique=True)
        mongo_users.create_index([("role", ASCENDING), ("is_verified", ASCENDING)])
        mongo_predictions.create_index([("user_id", ASCENDING), ("timestamp", DESCENDING)])
        mongo_consultations.create_index([("patient_user_id", ASCENDING), ("timestamp", DESCENDING)])
        mongo_consultations.create_index([("status", ASCENDING), ("timestamp", DESCENDING)])
        mongo_status_message = "MongoDB connected."
    except Exception as exc:
        mongo_db = None
        mongo_predictions = None
        mongo_users = None
        mongo_consultations = None
        app.logger.exception("MongoDB connection failed")
        mongo_status_message = (
            f"{simplify_mongo_error(exc)} (Error type: {exc.__class__.__name__})"
        )


def preprocess_image(image_file) -> np.ndarray:
    image = Image.open(image_file).convert("RGB")
    image = image.resize(IMG_SIZE)
    image_array = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(image_array, axis=0)


def save_uploaded_image(image_file) -> tuple[str, str]:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    original_name = secure_filename(image_file.filename) or "uploaded-image.jpg"
    extension = Path(original_name).suffix.lower()
    if extension not in ALLOWED_IMAGE_EXTENSIONS:
        extension = ".jpg"
    stored_name = f"{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}_{uuid4().hex[:8]}{extension}"
    target_path = UPLOAD_DIR / stored_name
    image_file.save(target_path)
    image_file.stream.seek(0)
    return original_name, f"/static/uploads/{stored_name}"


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


def is_user_verified(user: dict) -> bool:
    return bool(user.get("is_verified", user.get("role") != "doctor"))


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


def verified_doctor_required(fn):
    @wraps(fn)
    def wrapper(user, *args, **kwargs):
        if user.get("role") == "doctor" and not is_user_verified(user):
            return jsonify({"error": "Doctor account is pending admin verification."}), 403
        return fn(user, *args, **kwargs)

    return wrapper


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
                "is_verified": is_user_verified(user),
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
        "is_verified": role != "doctor",
        "verified_at": now_iso() if role != "doctor" else None,
        "password_hash": generate_password_hash(password),
        "created_at": now_iso(),
    }
    result = mongo_users.insert_one(created)
    session["user_id"] = str(result.inserted_id)

    return jsonify(
        {
            "message": (
                "Registration successful. Doctor account requires admin verification."
                if role == "doctor"
                else "Registration successful."
            ),
            "user": {
                "id": str(result.inserted_id),
                "name": name,
                "email": email,
                "role": role,
                "is_verified": role != "doctor",
            },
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
                "is_verified": is_user_verified(user),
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

    original_filename, image_url = save_uploaded_image(image_file)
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
        "image_url": image_url,
        "timestamp": now_iso(),
    }

    prediction_record = {
        "user_id": str(user["_id"]),
        "user_name": user["name"],
        "user_email": user["email"],
        "user_role": user["role"],
        "filename": original_filename,
        "image_url": image_url,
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
    if mongo_predictions is None:
        return jsonify({"error": "Prediction history is unavailable. Consultation needs a saved prediction."}), 503

    payload = request.get_json(silent=True) or {}
    message = (payload.get("message") or "").strip()
    prediction_id = (payload.get("prediction_id") or "").strip()

    if not message:
        return jsonify({"error": "message is required."}), 400
    if not prediction_id:
        return jsonify({"error": "prediction_id is required."}), 400

    try:
        prediction_oid = ObjectId(prediction_id)
    except Exception:
        return jsonify({"error": "Invalid prediction_id."}), 400

    prediction_doc = mongo_predictions.find_one(
        {"_id": prediction_oid, "user_id": str(user["_id"])},
        {"disease": 1, "confidence": 1, "analysis": 1, "filename": 1, "image_url": 1, "timestamp": 1},
    )
    if not prediction_doc:
        return jsonify({"error": "Prediction not found for this patient."}), 404

    request_doc = {
        "patient_user_id": str(user["_id"]),
        "patient_name": user["name"],
        "patient_email": user["email"],
        "message": message,
        "prediction_id": prediction_id,
        "prediction_snapshot": {
            "disease": prediction_doc.get("disease"),
            "confidence": prediction_doc.get("confidence"),
            "analysis": prediction_doc.get("analysis", []),
            "filename": prediction_doc.get("filename"),
            "image_url": prediction_doc.get("image_url"),
            "predicted_at": prediction_doc.get("timestamp"),
        },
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
@roles_required("doctor")
@verified_doctor_required
def consultation_queue(_user):
    if mongo_consultations is None:
        return jsonify({"error": mongo_status_message}), 503

    status = (request.args.get("status") or "pending").strip().lower()
    query = {} if status == "all" else {"status": status}
    items = mongo_consultations.find(query).sort("timestamp", -1).limit(50)
    return jsonify({"requests": [serialize_document(item) for item in items]})


@app.route("/api/consultation/respond/<request_id>", methods=["POST"])
@login_required
@roles_required("doctor")
@verified_doctor_required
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


@app.route("/api/admin/verify-doctor/<user_id>", methods=["POST"])
@login_required
@roles_required("admin")
def admin_verify_doctor(_user, user_id):
    if mongo_users is None:
        return jsonify({"error": mongo_status_message}), 503

    payload = request.get_json(silent=True) or {}
    verified = payload.get("verified", True)
    if not isinstance(verified, bool):
        return jsonify({"error": "verified must be true or false."}), 400

    try:
        doctor_oid = ObjectId(user_id)
    except Exception:
        return jsonify({"error": "Invalid doctor user id."}), 400

    doctor = mongo_users.find_one({"_id": doctor_oid})
    if not doctor:
        return jsonify({"error": "User not found."}), 404
    if doctor.get("role") != "doctor":
        return jsonify({"error": "Selected user is not a doctor."}), 400

    update = {
        "$set": {
            "is_verified": verified,
            "verified_at": now_iso() if verified else None,
        }
    }
    mongo_users.update_one({"_id": doctor_oid}, update)
    status = "verified" if verified else "unverified"
    return jsonify({"message": f"Doctor {doctor.get('name', '')} marked as {status}."})


@app.route("/api/admin/remove-user/<user_id>", methods=["POST"])
@login_required
@roles_required("admin")
def admin_remove_user(current_admin, user_id):
    if mongo_users is None:
        return jsonify({"error": mongo_status_message}), 503

    try:
        target_oid = ObjectId(user_id)
    except Exception:
        return jsonify({"error": "Invalid user id."}), 400

    target_user = mongo_users.find_one({"_id": target_oid})
    if not target_user:
        return jsonify({"error": "User not found."}), 404

    if str(target_user["_id"]) == str(current_admin["_id"]):
        return jsonify({"error": "You cannot remove your own admin account."}), 400

    if target_user.get("role") == "admin":
        admin_count = mongo_users.count_documents({"role": "admin"})
        if admin_count <= 1:
            return jsonify({"error": "Cannot remove the last admin account."}), 400

    removed_user = mongo_users.delete_one({"_id": target_oid})
    if removed_user.deleted_count == 0:
        return jsonify({"error": "User removal failed."}), 500

    deleted_predictions = 0
    deleted_consultations = 0
    updated_consultations = 0
    target_id = str(target_user["_id"])

    if mongo_predictions is not None:
        deleted_predictions = mongo_predictions.delete_many({"user_id": target_id}).deleted_count

    if mongo_consultations is not None:
        deleted_consultations = mongo_consultations.delete_many(
            {"patient_user_id": target_id}
        ).deleted_count
        updated_consultations = mongo_consultations.update_many(
            {"doctor_id": target_id},
            {"$set": {"doctor_id": None, "doctor_name": "Removed User"}},
        ).modified_count

    return jsonify(
        {
            "message": f"User {target_user.get('name', '')} removed successfully.",
            "deleted_predictions": deleted_predictions,
            "deleted_consultations": deleted_consultations,
            "updated_consultations": updated_consultations,
        }
    )


@app.route("/api/admin/system-stats", methods=["GET"])
@login_required
@roles_required("admin")
def admin_system_stats(_user):
    if mongo_db is None:
        return jsonify({"error": mongo_status_message}), 503

    users_total = mongo_users.count_documents({}) if mongo_users is not None else 0
    patients_total = mongo_users.count_documents({"role": "patient"}) if mongo_users is not None else 0
    doctors_total = mongo_users.count_documents({"role": "doctor"}) if mongo_users is not None else 0
    verified_doctors_total = (
        mongo_users.count_documents({"role": "doctor", "is_verified": True})
        if mongo_users is not None
        else 0
    )
    admins_total = mongo_users.count_documents({"role": "admin"}) if mongo_users is not None else 0

    predictions_total = (
        mongo_predictions.count_documents({}) if mongo_predictions is not None else 0
    )
    consultations_total = (
        mongo_consultations.count_documents({}) if mongo_consultations is not None else 0
    )
    consultations_pending = (
        mongo_consultations.count_documents({"status": "pending"})
        if mongo_consultations is not None
        else 0
    )
    consultations_responded = (
        mongo_consultations.count_documents({"status": "responded"})
        if mongo_consultations is not None
        else 0
    )

    recent_predictions = []
    if mongo_predictions is not None:
        rows = (
            mongo_predictions.find(
                {},
                {
                    "_id": 0,
                    "user_name": 1,
                    "disease": 1,
                    "confidence": 1,
                    "timestamp": 1,
                },
            )
            .sort("timestamp", -1)
            .limit(5)
        )
        recent_predictions = list(rows)

    recent_consultations = []
    if mongo_consultations is not None:
        rows = (
            mongo_consultations.find(
                {},
                {
                    "_id": 0,
                    "patient_name": 1,
                    "status": 1,
                    "doctor_name": 1,
                    "timestamp": 1,
                    "responded_at": 1,
                },
            )
            .sort("timestamp", -1)
            .limit(5)
        )
        recent_consultations = list(rows)

    return jsonify(
        {
            "users": {
                "total": users_total,
                "patients": patients_total,
                "doctors": doctors_total,
                "verified_doctors": verified_doctors_total,
                "admins": admins_total,
            },
            "activity": {
                "predictions_total": predictions_total,
                "consultations_total": consultations_total,
                "consultations_pending": consultations_pending,
                "consultations_responded": consultations_responded,
            },
            "recent_predictions": recent_predictions,
            "recent_consultations": recent_consultations,
        }
    )


if __name__ == "__main__":
    init_model()
    init_mongodb()
    app.run(host="0.0.0.0", port=5000, debug=True)
