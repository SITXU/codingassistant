from flask import Flask, request, jsonify
from flask_sqlalchemy import SQLAlchemy
import jwt
import datetime

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'postgresql://username:password@rds-instance:5432/fibonacci_db'
db = SQLAlchemy(app)

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(120), nullable=False)

class Fibonacci(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    number = db.Column(db.Integer, nullable=False)
    result = db.Column(db.Integer, nullable=False)

@app.route('/register', methods=['POST'])
def register():
    username = request.json['username']
    password = request.json['password']
    user = User(username=username, password=password)
    db.session.add(user)
    db.session.commit()
    return jsonify({'message': 'User created successfully'}), 201

@app.route('/login', methods=['POST'])
def login():
    username = request.json['username']
    password = request.json['password']
    user = User.query.filter_by(username=username, password=password).first()
    if user:
        payload = {
            'exp': datetime.datetime.utcnow() + datetime.timedelta(days=1),
            'iat': datetime.datetime.utcnow(),
            'sub': user.id
        }
        token = jwt.encode(payload, 'secret_key', algorithm='HS256')
        return jsonify({'token': token})
    return jsonify({'message': 'Invalid credentials'}), 401

@app.route('/fibonacci', methods=['GET'])
def fibonacci():
    token = request.headers.get('Authorization')
    if token:
        try:
            payload = jwt.decode(token, 'secret_key', algorithms=['HS256'])
            number = request.args.get('number', type=int)
            if number:
                fib = Fibonacci.query.filter_by(number=number).first()
                if fib:
                    return jsonify({'result': fib.result})
                else:
                    result = fibonacci_result(number)
                    fib = Fibonacci(number=number, result=result)
                    db.session.add(fib)
                    db.session.commit()
                    return jsonify({'result': result})
            return jsonify({'message': 'Number is required'}), 400
        except jwt.ExpiredSignatureError:
            return jsonify({'message': 'Token has expired'}), 401
        except jwt.InvalidTokenError:
            return jsonify({'message': 'Invalid token'}), 401
    return jsonify({'message': 'Token is required'}), 401

def fibonacci_result(n):
    if n <= 1:
        return n
    else:
        return fibonacci_result(n-1) + fibonacci_result(n-2)

if __name__ == '__main__':
    app.run(debug=True)
