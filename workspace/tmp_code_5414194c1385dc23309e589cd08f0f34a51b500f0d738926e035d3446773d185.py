from flask import Flask, jsonify, request
import sqlite3
import os

app = Flask(__name__)

# Create a new SQLite database if it doesn't exist
def create_database():
    conn = sqlite3.connect('fibonacci.db')
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS fibonacci (
                n integer PRIMARY KEY,
                fib integer
                )""")
    conn.commit()
    conn.close()

create_database()

# Function to calculate Fibonacci number iteratively
def fibonacci(n):
    if n <= 0:
        return 0
    elif n == 1:
        return 1
    else:
        a, b = 0, 1
        for _ in range(2, n+1):
            a, b = b, a + b
        return b

# API endpoint to calculate Fibonacci number
@app.route('/fibonacci/<int:n>', methods=['GET'])
def get_fibonacci(n):
    conn = sqlite3.connect('fibonacci.db')
    c = conn.cursor()
    c.execute("SELECT fib FROM fibonacci WHERE n=?", (n,))
    row = c.fetchone()
    conn.close()
    if row is not None:
        return jsonify({"fibonacci": row[0]})
    else:
        fib = fibonacci(n)
        conn = sqlite3.connect('fibonacci.db')
        c = conn.cursor()
        c.execute("INSERT INTO fibonacci (n, fib) VALUES (?, ?)", (n, fib))
        conn.commit()
        conn.close()
        return jsonify({"fibonacci": fib})

# Error handling for invalid inputs
@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Not found"}), 404

@app.errorhandler(500)
def internal_server_error(error):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
