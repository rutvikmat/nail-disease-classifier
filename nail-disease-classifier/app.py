# app.py
import os
import json
import numpy as np
from datetime import datetime
from flask import Flask, request, render_template, redirect, url_for, send_from_directory, jsonify, make_response
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, login_user, logout_user, login_required, current_user, UserMixin
from flask_bcrypt import Bcrypt
from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, SubmitField
from wtforms.validators import DataRequired, Email, Length, EqualTo
from xhtml2pdf import pisa
from io import BytesIO

# --- App Config ---
app = Flask(__name__)
app.config['SECRET_KEY'] = 'supersecretkey'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# --- Extensions ---
db = SQLAlchemy(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# --- Models ---
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(60), nullable=False)

class PredictionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    filename = db.Column(db.String(120))
    prediction = db.Column(db.String(100))
    confidence = db.Column(db.String(10))
    date = db.Column(db.DateTime, default=datetime.utcnow)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- Forms ---
class RegisterForm(FlaskForm):
    email = StringField('Email', validators=[DataRequired(), Email()])
    password = PasswordField('Password', validators=[DataRequired(), Length(min=6)])
    confirm_password = PasswordField('Confirm Password', validators=[DataRequired(), EqualTo('password')])
    submit = SubmitField('Register')

class LoginForm(FlaskForm):
    email = StringField('Email', validators=[DataRequired(), Email()])
    password = PasswordField('Password', validators=[DataRequired()])
    submit = SubmitField('Login')

# --- Load Model ---
def load_model_and_classes():
    model = load_model('model/nail_classifier.h5')
    with open('model/class_names.json', 'r') as f:
        class_names = json.load(f)
    return model, class_names

model, CLASS_NAMES = load_model_and_classes()

# --- Disease Info ---
DISEASE_INFO = {
    "Acral_Lentiginous_Melanoma": "Acral Lentiginous Melanoma is a serious skin cancer that may appear under nails as dark streaks. Urgent consultation is advised.",
    "Healthy_Nail": "Your nail appears healthy with no visible signs of disease.",
    "Onychogryphosis": "Also called ram's horn nails, caused by thickening and curving. May need surgical care.",
    "blue_finger": "Blue discoloration may signal oxygen shortage. Could be due to circulatory issues.",
    "clubbing": "Nail clubbing indicates chronic heart or lung conditions. Medical attention is recommended.",
    "pitting": "Nail pitting is linked with psoriasis or autoimmune diseases. May require a dermatological opinion."
}

# --- Helper Functions ---
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_image(file_path):
    img = image.load_img(file_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    predictions = model.predict(img_array)
    confidence_score = np.max(predictions[0]) * 100
    predicted_class_index = np.argmax(predictions[0])
    predicted_class_name = CLASS_NAMES[predicted_class_index]
    return predicted_class_name, f"{confidence_score:.2f}"

# --- Routes ---
@app.route('/', methods=['GET', 'POST'])
@login_required
def index():
    if request.method == 'POST':
        file = request.files.get('file')
        if not file or file.filename == '' or not allowed_file(file.filename):
            return redirect(request.url)

        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        prediction, score = predict_image(file_path)
        description = DISEASE_INFO.get(prediction, "No information available.")

        if current_user.is_authenticated:
            record = PredictionHistory(
                user_id=current_user.id,
                filename=filename,
                prediction=prediction,
                confidence=score
            )
            db.session.add(record)
            db.session.commit()

        return render_template('result.html', prediction=prediction, score=score,
                               description=description, filename=filename)

    return render_template('index.html')

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/register', methods=['GET', 'POST'])
def register():
    form = RegisterForm()
    if form.validate_on_submit():
        hashed_pw = bcrypt.generate_password_hash(form.password.data).decode('utf-8')
        user = User(email=form.email.data, password=hashed_pw)
        db.session.add(user)
        db.session.commit()
        return redirect(url_for('login'))
    return render_template('register.html', form=form)

@app.route('/login', methods=['GET', 'POST'])
def login():
    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.filter_by(email=form.email.data).first()
        if user and bcrypt.check_password_hash(user.password, form.password.data):
            login_user(user)
            return redirect(url_for('index'))
    return render_template('login.html', form=form)

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/history')
@login_required
def history():
    records = PredictionHistory.query.filter_by(user_id=current_user.id).order_by(PredictionHistory.date.desc()).all()
    return render_template('history.html', records=records)

@app.route('/download_report/<filename>/<prediction>/<score>')
@login_required
def download_report(filename, prediction, score):
    html = render_template('report_template.html', filename=filename, prediction=prediction, score=score)
    result = BytesIO()
    pisa.CreatePDF(BytesIO(html.encode("utf-8")), dest=result)
    response = make_response(result.getvalue())
    response.headers['Content-Type'] = 'application/pdf'
    response.headers['Content-Disposition'] = 'attachment; filename=report.pdf'
    return response

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)