from fileinput import filename
from importlib.resources import path
import os
import uuid
import os
import cv2
import flask
import joblib
import mysql.connector
from sklearn import svm
import werkzeug.utils

from flask import Flask, request, redirect, render_template, flash, session, url_for

# ================= FLASK APP =================
app = Flask(__name__)
app.secret_key = "secret123"

app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

# ================= CREATE FOLDERS =================
os.makedirs("static/uploads", exist_ok=True)
os.makedirs("static/dataset/genuine", exist_ok=True)
os.makedirs("static/dataset/forged", exist_ok=True)

UPLOAD_FOLDER = "static/uploads"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ================= LOAD MODELS =================
try:
    svm_model = joblib.load("models/svm_model.pkl")
    knn_model = joblib.load("models/knn_model.pkl")
    rf_model = joblib.load("models/rf_model.pkl")
    scaler = joblib.load("models/scaler.pkl")

    print("All Models Loaded Successfully ✅")

except Exception as e:
    print("Model Loading Failed ❌", e)

    svm_model = None
    knn_model = None
    rf_model = None
    scaler = None

# ================= DATABASE CONNECTION =================
def get_db():
    try:
        conn = mysql.connector.connect(
            host="localhost",
            user="root",
            password="",
            database="signature_db",
            connection_timeout=10
        )

        return conn

    except mysql.connector.Error as err:
        print("Database Connection Error:", err)
        return None

# ================= HOME =================
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

# ================= ADMIN LOGIN =================
@app.route('/admin_login', methods=['GET', 'POST'])
def admin_login():

    if request.method == 'POST':

        username = request.form['username']
        password = request.form['password']

        admins = {
            "Apoorva": "apoorva123",
            "Theertha": "theertha123"
        }

        if username in admins and admins[username] == password:

            session['admin'] = True
            session['admin_name'] = username

            return redirect('/admin_dashboard')

        flash("Invalid Admin Credentials ❌")

    return render_template('admin_login.html')

# ================= ADMIN DASHBOARD =================
@app.route('/admin_dashboard')
def admin_dashboard():

    if 'admin' not in session:
        return redirect('/admin_login')

    conn = get_db()

    if conn is None:
        return "Database Connection Failed ❌"

    cursor = conn.cursor()

    try:
        cursor.execute("SELECT COUNT(*) FROM user")
        total_users = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM signature_data")
        total_signatures = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM signature_data WHERE label='genuine'")
        genuine_count = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM signature_data WHERE label='forged'")
        forged_count = cursor.fetchone()[0]

        cursor.execute("""
            SELECT uploaded_by, label, file_path
            FROM signature_data
            ORDER BY signature_id DESC
            LIMIT 5
        """)

        recent_data = cursor.fetchall()

    except Exception as e:
        print("Dashboard Error:", e)

        total_users = 0
        total_signatures = 0
        genuine_count = 0
        forged_count = 0
        recent_data = []

    finally:
        cursor.close()
        conn.close()

    return render_template(
        'admin_dashboard.html',
        total_users=total_users,
        total_signatures=total_signatures,
        genuine_count=genuine_count,
        forged_count=forged_count,
        recent_data=recent_data
    )

# ================= ADMIN UPLOAD =================
@app.route('/admin_upload', methods=['GET', 'POST'])
def admin_upload():

    if request.method == 'POST':

        genuine_files = request.files.getlist('genuine')
        forged_files = request.files.getlist('forged')

        conn = get_db()
        cursor = conn.cursor()

        user_id = 1

        # ================= GENUINE FILES =================
        for file in genuine_files:

            if file.filename != "":

                filepath = "static/uploads/" + file.filename

                file.save(filepath)

                query = """
                INSERT INTO signature_data
                (user_id, file_path, label, prediction, uploaded_by)
                VALUES (%s, %s, %s, %s, %s)
                """

                values = (
                    user_id,
                    filepath,
                    "genuine",
                    "Genuine",
                    "admin"
                )

                cursor.execute(query, values)

        # ================= FORGED FILES =================
        for file in forged_files:

            if file.filename != "":

                filepath = "static/uploads/" + file.filename

                file.save(filepath)

                query = """
                INSERT INTO signature_data
                (user_id, file_path, label, prediction, uploaded_by)
                VALUES (%s, %s, %s, %s, %s)
                """

                values = (
                    user_id,
                    filepath,
                    "forged",
                    "Forged",
                    "admin"
                )

                cursor.execute(query, values)

        conn.commit()

        cursor.close()
        conn.close()

        return render_template(
            'admin_upload.html',
            success="Signatures Uploaded Successfully"
        )

    return render_template('admin_upload.html')

# ================= SIGNATURE DASHBOARD =================
@app.route('/dashboard/signatures')
def dashboard_signatures():

    if 'admin' not in session:
        return redirect('/admin_login')

    conn = get_db()

    cursor = conn.cursor(dictionary=True)

    cursor.execute(
        "SELECT * FROM signature_data ORDER BY signature_id DESC"
    )

    signatures = cursor.fetchall()

    cursor.close()
    conn.close()

    return render_template(
        "view_signatures.html",
        signatures=signatures
    )
# ================= MODEL COMPARISON =================
@app.route('/model_comparison')
def model_comparison():

    if 'admin' not in session:
        return redirect('/admin_login')

    # Replace with your real accuracies from training
    data = {
        "SVM": 0.998,
        "KNN": 0.872,
        "Random Forest": 1.000
    }

    return render_template("model_comparison.html", data=data)
def predict_signature(path):

    if svm_model is None or knn_model is None or rf_model is None:
        return {
            "SVM": "Model Not Loaded ❌",
            "KNN": "Model Not Loaded ❌",
            "Random Forest": "Model Not Loaded ❌"
        }

    # ================= LOAD IMAGE =================
    img = cv2.imread(path, 0)

    if img is None:
        return {
            "SVM": "Invalid Image ❌",
            "KNN": "Invalid Image ❌",
            "Random Forest": "Invalid Image ❌"
        }

    # ================= PREPROCESS =================
    img = cv2.resize(img, (50, 50))

    _, img = cv2.threshold(
        img,
        127,
        255,
        cv2.THRESH_BINARY
    )

    img = img / 255.0

    img = img.flatten().reshape(1, -1)

    img = scaler.transform(img)

    # ================= PREDICTIONS =================
    svm_pred = svm_model.predict(img)[0]
    knn_pred = knn_model.predict(img)[0]
    rf_pred = rf_model.predict(img)[0]

    print("SVM RAW:", svm_pred)
    print("KNN RAW:", knn_pred)
    print("RF RAW:", rf_pred)

    # ================= NORMALIZE OUTPUT =================
    def to_num(x):
        x = str(x).lower().strip()
        return 1 if x == "genuine" or x == "1" else 0

    return {
        "SVM": "Genuine" if to_num(svm_pred) == 1 else "Forged",
        "KNN": "Genuine" if to_num(knn_pred) == 1 else "Forged",
        "Random Forest": "Genuine" if to_num(rf_pred) == 1 else "Forged"
    }
# ================= DASHBOARD users =================
@app.route('/dashboard_users')
def dashboard_users():

    conn = get_db()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("SELECT * FROM user")
    users = cursor.fetchall()

    cursor.close()
    conn.close()

    return render_template("view_users.html", users=users)
# ================= USER DASHBOARD =================
@app.route('/user_dashboard')
def user_dashboard():

    if 'user_id' not in session:
        return redirect('/user_login')

    username = session.get('name')   # ✅ FIXED

    return render_template('user_dashboard.html', username=username)
# ================= USER UPLOAD =================
@app.route('/user_upload', methods=['GET', 'POST'])
def user_upload():
    print("🔥 USER UPLOAD ROUTE HIT")
    if 'user_id' not in session:
        return redirect('/user_login')

    result = None
    svm = knn = rf = None
    image_path = None

    if request.method == 'POST':

        file = request.files.get('signature')

        if not file or file.filename == '':
            flash("Please upload a signature file ❌")
            return redirect('/user_upload')

        # ================= SAVE FILE =================
        filename = str(uuid.uuid4()) + "_" + file.filename
        upload_folder = 'static/uploads'
        os.makedirs(upload_folder, exist_ok=True)

        path = os.path.join(upload_folder, filename)
        file.save(path)

        # ================= PREDICT =================
        result_data = predict_signature(path)

        if any("❌" in result_data[key] for key in ["SVM", "KNN", "Random Forest"]):
            flash("Image error ❌")
            return redirect('/user_upload')

        svm = result_data["SVM"]
        knn = result_data["KNN"]
        rf = result_data["Random Forest"]

        # convert to numeric votes
        def to_num(x):
            
            return 1 if str(x).strip().lower() == "genuine" else 0

        votes = [
            to_num(svm),
            to_num(knn),
            to_num(rf)
        ]

        result = "Genuine" if votes.count(1) >= 2 else "Forged"
        image_path = path

        # ================= 🔥 DEBUG PRINT (ADDED HERE) =================
        print("===== MODEL OUTPUT DEBUG =====")
        print("SVM:", svm)
        print("KNN:", knn)
        print("RF:", rf)
        print("VOTES:", votes)
        print("FINAL RESULT:", result)
        print("================================")

        # ================= DATABASE =================
        conn = get_db()
        cursor = conn.cursor()

        try:
            # ---------- SAVE IN signature_data ----------
            cursor.execute("""
                INSERT INTO signature_data
                (user_id, file_path, label, uploaded_by)
                VALUES (%s, %s, %s, %s)
            """, (
                session['user_id'],
                path,
                result,
                'user'
            ))

            # ---------- SAVE IN signature_report ----------
            cursor.execute("""
                INSERT INTO signature_report
                (user_id, signature_image, verification_result)
                VALUES (%s, %s, %s)
            """, (
                session['user_id'],
                path,
                result
            ))

            conn.commit()

        except Exception as e:
            print("DB Error:", e)
            flash("Database error ❌")
            return redirect('/user_upload')

        finally:
            cursor.close()
            conn.close()

    return render_template(
        'user_upload.html',
        result=result,
        svm=svm,
        knn=knn,
        rf=rf,
        image_path=image_path
    )
# ================= VIEW RESULT =================
@app.route('/view_result')
def view_result():

    if 'user_id' not in session:
        return redirect('/user_login')

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, user_id, file_path, label
        FROM signature_data
        WHERE user_id = %s
        ORDER BY id DESC
    """, (session['user_id'],))

    data = cursor.fetchall()
    cursor.close()
    conn.close()

    return render_template('view_result.html', results=data)
# ================= GIVE FEEDBACK =================
@app.route('/give_feedback', methods=['GET', 'POST'])
def give_feedback():

    if 'user_id' not in session:
        return redirect('/user_login')

    if request.method == 'POST':

        message = request.form.get('feedback')

        if not message:
            flash("Feedback cannot be empty ❌")
            return redirect('/give_feedback')

        conn = get_db()

        if conn is None:
            flash("Database Connection Failed ❌")
            return redirect('/give_feedback')

        cursor = conn.cursor()

        try:
            cursor.execute(
                "INSERT INTO feedback (user_id, message) VALUES (%s, %s)",
                (session['user_id'], message)
            )

            conn.commit()
            flash("Feedback Submitted Successfully ✅")

        except Exception as e:
            print("Feedback Error:", e)
            flash("Feedback Failed ❌")

        finally:
            cursor.close()
            conn.close()

        # ✅ IMPORTANT CHANGE (show message on same page)
        return redirect('/give_feedback')

    return render_template('give_feedback.html')
# ================= MY REPORTS =================
@app.route('/my_reports')
def my_reports():

    if 'user_id' not in session:
        return redirect('/user_login')

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT signature_image, verification_result, created_at
        FROM signature_report
        WHERE user_id = %s
        ORDER BY report_id DESC
    """, (session['user_id'],))

    reports = cursor.fetchall()

    cursor.close()
    conn.close()

    return render_template("my_reports.html", reports=reports)

# ================= USER ROUTES =================
# ================= USER REGISTRATION  =================
@app.route('/user_register', methods=['GET', 'POST'])
def user_register():

    if request.method == 'POST':

        name = request.form['name']
        email = request.form['email']
        password = request.form['password']

        conn = get_db()
        cursor = conn.cursor()

        try:
            cursor.execute(
                "INSERT INTO user (name, email, password) VALUES (%s, %s, %s)",
                (name, email, password)
            )

            conn.commit()

            flash("Registration Successful ✅")
            return redirect(url_for('user_login'))   # ✅ IMPORTANT

        except Exception as e:
            print(e)
            flash("Registration Failed ❌")

        finally:
            cursor.close()
            conn.close()

    return render_template('user_register.html')
# ================= USER LOGIN =================
@app.route('/user_login', methods=['GET', 'POST'])
def user_login():

    if request.method == 'POST':

        name = request.form['name']
        password = request.form['password']

        conn = get_db()
        if conn is None:
            flash("Database Connection Failed ❌")
            return redirect('/user_login')

        cursor = conn.cursor()

        try:
            cursor.execute(
                "SELECT user_id, name, password FROM user WHERE name=%s",
                (name,)
            )

            user = cursor.fetchone()

        except Exception as e:
            print("Login Error:", e)
            flash("Something went wrong ❌")
            return redirect('/user_login')

        finally:
            cursor.close()
            conn.close()

        # ❌ user not found
        if user is None:
            flash("Invalid Username ❌")
            return redirect('/user_login')

        db_password = user[2]

        # ❌ password check
        if db_password != password:
            flash("Invalid Password ❌")
            return redirect('/user_login')

        # ✅ SUCCESS LOGIN
        session['user_id'] = user[0]
        session['name'] = user[1]

        flash("Login Successful ✅")

        return redirect(url_for('user_dashboard'))

    return render_template('user_login.html')
# ================= LOGOUT =================
@app.route('/logout')
def logout():
    session.clear()   # clears user session
    return redirect('/user_login')   # or index page
# ================= RUN =================
if __name__ == '__main__':
    app.run(debug=True)