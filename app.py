import cv2
import mediapipe as mp
import random
import time
import numpy as np
import base64
import eventlet
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from flask_socketio import SocketIO, emit, join_room
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash

# --- Configuration ---
app = Flask(__name__)

app.config['SECRET_KEY'] = 'secret_key_12345' 
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///rps_users.db' 
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

ROUND_LIMIT = 10 
RESULT_DISPLAY_DURATION = 2.0 

db = SQLAlchemy(app)
socketio = SocketIO(app, async_mode='eventlet') 

# --- Database Models --- 

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)
    scores = db.relationship('Score', backref='player', lazy='dynamic')

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class Score(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    player_score = db.Column(db.Integer, default=0)
    computer_score = db.Column(db.Integer, default=0)
    game_date = db.Column(db.DateTime, default=db.func.current_timestamp())

# Create database tables
with app.app_context():
    db.create_all()

# --- Game State Variables ---
game_states = {} 

def initialize_game_state(user_id):
    """Initializes or resets the game state for a specific user."""
    global game_states
    
    game_states[user_id] = {
        'ROUND_LIMIT': ROUND_LIMIT,
        'player_score': 0,
        'computer_score': 0,
        'current_round': 1,
        'game_phase': "READY",
        'player_move': "NONE",
        'computer_move': "NONE",
        'last_winner': "N/A",
        'result_timer_start': 0.0,
        'countdown_start_time': 0.0,
        'current_detection': "NONE"
    }

# --- MediaPipe and OpenCV Setup ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=1,
    min_detection_confidence=0.7, 
    min_tracking_confidence=0.7
)
mp_drawing = mp.solutions.drawing_utils

TIP_IDS = [8, 12, 16, 20]
BASE_IDS = [6, 10, 14, 18] 

# --- Game Logic Functions ---

def get_gesture(hand_landmarks_list):
    if not hand_landmarks_list:
        return "ROCK" 

    finger_status = [] 
    # Thumb
    if hand_landmarks_list[4][2] < hand_landmarks_list[3][2]: 
        finger_status.append(1)
    else:
        finger_status.append(0)

    # Other fingers
    for i in range(4):
        tip_id = TIP_IDS[i]
        base_id = BASE_IDS[i]
        if hand_landmarks_list[tip_id][2] < hand_landmarks_list[base_id][2]:
            finger_status.append(1)
        else:
            finger_status.append(0)

    # Logic
    if finger_status.count(1) <= 1: 
        return "ROCK"
    if finger_status.count(1) == 2 or (finger_status[1] == 1 and finger_status[2] == 1 and finger_status.count(1) <= 3): 
        return "SCISSORS" 
    if finger_status.count(1) >= 4:
        return "PAPER" 
    return "UNKNOWN"


def check_winner(player, computer):
    if player == computer:
        return "TIE"
    if (player == "ROCK" and computer == "SCISSORS") or \
       (player == "SCISSORS" and computer == "PAPER") or \
       (player == "PAPER" and computer == "ROCK"):
        return "PLAYER"
    return "COMPUTER"


def draw_ui_and_status(frame, state):
    h, w, _ = frame.shape
    color = (255, 255, 255) 
    text = ""
    current_time = time.time()
    
    if state['game_phase'] == "READY":
        text = "Show Your Hand!"
    elif state['game_phase'] == "COUNTDOWN":
        time_left = 4 - int(current_time - state['countdown_start_time'])
        text = f"{max(0, time_left)}"
        color = (0, 255, 255)
    elif state['game_phase'] == "CAPTURE":
        text = f"MOVE: {state['current_detection']}"
        color = (0, 165, 255)
    elif state['game_phase'] == "RESULT":
        if state['last_winner'] == "PLAYER":
            text = "YOU WIN!"
            color = (0, 255, 0)
        elif state['last_winner'] == "COMPUTER":
            text = "YOU LOSE!"
            color = (0, 0, 255)
        else:
            text = "TIE!"
            color = (255, 255, 0)
    elif state['game_phase'] == "GAME_OVER":
        text = "GAME OVER"
        color = (255, 0, 255)
    
    if text:
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)[0]
        text_x = (w - text_size[0]) // 2
        text_y = (h + text_size[1]) // 2
        cv2.putText(frame, text, (text_x + 2, text_y + 2), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 4, cv2.LINE_AA)
    
    return frame

def decode_image_data(data):
    try:
        encoded_data = data.split(',')[1] 
        np_arr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        return frame
    except Exception:
        return None

def encode_image_to_base64(frame):
    ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    if not ret:
        return ""
    jpg_as_text = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/jpeg;base64,{jpg_as_text}"

# --- Routes ---

@app.route('/')
def home():
    return render_template('app_combined.html', username=session.get('username', 'Guest'))

@app.route('/login', methods=['POST'])
def login():
    username = request.form['username']
    password = request.form['password']
    user = User.query.filter_by(username=username).first()
    if user and user.check_password(password):
        session['user_id'] = user.id
        session['username'] = user.username
        return redirect(url_for('home')) 
    return "Invalid credentials.", 401 

@app.route('/register', methods=['POST'])
def register():
    username = request.form['username']
    password = request.form['password']
    if User.query.filter_by(username=username).first():
        return "Username already taken.", 409
    new_user = User(username=username)
    new_user.set_password(password)
    db.session.add(new_user)
    db.session.commit()
    session['user_id'] = new_user.id
    session['username'] = new_user.username
    return redirect(url_for('home'))

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('home')) 

@app.route('/scores_data')
def scores_data():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    user_id = session['user_id']
    all_scores = Score.query.filter_by(user_id=user_id).order_by(Score.game_date.desc()).limit(10).all() 
    scores_list = [{
        'player_score': s.player_score,
        'computer_score': s.computer_score,
        'game_date': s.game_date.isoformat()
    } for s in all_scores]
    return jsonify({'scores': scores_list})

# --- Socket Handlers ---

@socketio.on('connect')
def handle_connect():
    user_id = session.get('user_id')
    if not user_id:
        return False
    if user_id not in game_states:
        initialize_game_state(user_id)
    join_room(str(user_id))

@socketio.on('complete_game')
def handle_complete_game():
    """Saves score, resets state, and sets phase to GAME_OVER to show New Game button."""
    user_id = session.get('user_id')
    if not user_id or user_id not in game_states:
        return
    
    state = game_states[user_id]
    
    # 1. Save Score
    if state['current_round'] > 1 or state['player_score'] > 0 or state['computer_score'] > 0:
        with app.app_context():
            final_score = Score(
                user_id=user_id,
                player_score=state['player_score'],
                computer_score=state['computer_score']
            )
            db.session.add(final_score)
            db.session.commit()
    
    # 2. Reset Game State to defaults
    initialize_game_state(user_id)
    
    # 3. Force phase to GAME_OVER so UI shows 'Start New Game' button
    game_states[user_id]['game_phase'] = "GAME_OVER"
    
    # 4. Emit update
    socketio.emit('game_update', game_states[user_id], room=str(user_id))

@socketio.on('video_frame')
def handle_video_frame(data):
    user_id = session.get('user_id')
    if not user_id or user_id not in game_states:
        return

    state = game_states[user_id]
    current_time = time.time()
    
    frame = decode_image_data(data['image'])
    if frame is None:
        return

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    
    results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    hand_landmarks_list = []
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            for id, lm in enumerate(hand_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                hand_landmarks_list.append([id, cx, cy])

    # --- Logic ---
    current_detection = get_gesture(hand_landmarks_list)
    state['current_detection'] = current_detection 

    # Only run game logic if NOT in GAME_OVER state
    if state['game_phase'] != "GAME_OVER":
        if state['game_phase'] == "READY":
            if hand_landmarks_list:
                state['game_phase'] = "COUNTDOWN"
                state['countdown_start_time'] = current_time
                
        elif state['game_phase'] == "COUNTDOWN":
            if (current_time - state['countdown_start_time']) >= 4.0:
                state['game_phase'] = "CAPTURE"
                
        elif state['game_phase'] == "CAPTURE":
            if state['current_detection'] != "UNKNOWN":
                state['player_move'] = state['current_detection'] 
                state['computer_move'] = random.choice(["ROCK", "PAPER", "SCISSORS"])
                state['last_winner'] = check_winner(state['player_move'], state['computer_move'])
                
                if state['last_winner'] == "PLAYER":
                    state['player_score'] += 1
                elif state['last_winner'] == "COMPUTER":
                    state['computer_score'] += 1
                
                state['game_phase'] = "RESULT"
                state['result_timer_start'] = current_time

        elif state['game_phase'] == "RESULT":
            if (current_time - state['result_timer_start']) >= RESULT_DISPLAY_DURATION:
                state['current_round'] += 1
                if state['current_round'] > state['ROUND_LIMIT']:
                    state['game_phase'] = "GAME_OVER"
                    # Auto-save at limit
                    with app.app_context():
                        final_score = Score(
                            user_id=user_id,
                            player_score=state['player_score'],
                            computer_score=state['computer_score']
                        )
                        db.session.add(final_score)
                        db.session.commit()
                else:
                    state['game_phase'] = "READY"

    frame_with_ui = draw_ui_and_status(frame, state)
    base64_img = encode_image_to_base64(frame_with_ui)
    
    socketio.emit('processed_frame', {'image': base64_img}, room=str(user_id))
    socketio.emit('game_update', state, room=str(user_id))


@socketio.on('new_game')
def handle_new_game(data):
    user_id = session.get('user_id')
    if user_id:
        initialize_game_state(user_id)
        
@socketio.on('disconnect')
def handle_disconnect():
    pass 

if __name__ == '__main__':
    eventlet.monkey_patch() 
    socketio.run(app, debug=True, port=5000)